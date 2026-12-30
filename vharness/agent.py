"""Harbor agent of the harness: builds the gateway client, toolbox, history and trajectory and runs the control loop.

Use with `track2 run --agent-import-path vharness.agent:VAgent`. Any `--ak name=value` that names a field of
`contracts.Settings` overrides it (`--ak reasoning_effort=low --ak max_steps=80 --ak model=v-swift`); other kwargs go
to Harbor untouched.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import time
import traceback
import types
import typing
from pathlib import Path
from typing import Any, Mapping

from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.agents.terminus_2.terminus_2 import Terminus2

from . import __version__
from .contracts import INFRA_ERROR_NAMES, Settings
from .loop import run_loop
from .prompts import IMAGE_MEMORY_HINT, SCREEN_NOTE_HTTP, SCREEN_NOTE_X, SCREEN_PROMPT, SYSTEM_PROMPT

MODELS_ENV = "VNPTAI_MODELS"
TRAJECTORY_NAME = "trajectory.json"
PREFERRED_MODEL_SUFFIX = "v-pro"
SETUP_TIMEOUT_SEC = 150
CLOSE_TIMEOUT_SEC = 5
DESKTOP_CONTEXT_BUDGET = 18000
DESKTOP_REASONING_DIGEST = 500
GENERAL_REASONING_DIGEST = 600     # the model answers with reasoning only: without this it forgets what it read in an image
DESKTOP_PROGRESS_NUDGE_SEC = 210
GENERAL_PROGRESS_NUDGE_SEC = 240
# import name -> pip name: what office tasks need and the task image may lack
SETUP_PACKAGES = (("openpyxl", "openpyxl"), ("docx", "python-docx"), ("PIL", "pillow"), ("pypdf", "pypdf"))

_NONE_WORDS = ("", "none", "null")
_TRUE_WORDS = ("true", "1", "yes", "on")
_FALSE_WORDS = ("false", "0", "no", "off")


# ---------------------------------------------------------------- pure helpers

def _setting_types() -> dict[str, tuple[type, bool]]:
    """Field name of Settings -> (plain type, whether None is allowed)."""
    found: dict[str, tuple[type, bool]] = {}
    for name, hint in typing.get_type_hints(Settings).items():
        if typing.get_origin(hint) in (typing.Union, types.UnionType):
            plain = [arg for arg in typing.get_args(hint) if arg is not type(None)]
            found[name] = (plain[0], True)
        else:
            found[name] = (hint, False)
    return found


SETTING_TYPES = _setting_types()


def coerce_setting(name: str, value: Any) -> Any:
    """Turn an agent kwarg (a string, or already typed by Harbor's JSON parsing) into the type of that setting.

    KeyError when `name` is not a setting, ValueError when the value does not fit.
    """
    kind, optional = SETTING_TYPES[name]
    if isinstance(value, str):
        value = value.strip()
        if optional and value.lower() in _NONE_WORDS:
            return None
    if value is None:
        if optional:
            return None
        raise ValueError(f"{name} cannot be empty")
    try:
        if kind is bool:
            if isinstance(value, bool):
                return value
            word = str(value).lower()
            if word in _TRUE_WORDS:
                return True
            if word in _FALSE_WORDS:
                return False
            raise ValueError("expected true/false/1/0")
        if isinstance(value, bool):
            raise ValueError("a boolean is not a number or a name")
        if kind is int:
            number = float(value)
            if number != int(number):
                raise ValueError("expected a whole number")
            return int(number)
        if kind is float:
            return float(value)
        if kind is str:
            return str(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}={value!r}: {exc}") from None
    raise ValueError(f"{name}: unsupported setting type {kind!r}")


def split_agent_kwargs(kwargs: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """(kwargs that name a setting, everything else)."""
    ours = {name: value for name, value in (kwargs or {}).items() if name in SETTING_TYPES}
    rest = {name: value for name, value in (kwargs or {}).items() if name not in SETTING_TYPES}
    return ours, rest


def build_settings(overrides: Mapping[str, Any] | None) -> tuple[Settings, list[str]]:
    """Defaults with the overrides applied. A value that does not fit keeps the default and is reported."""
    settings, problems = Settings(), []
    for name, value in (overrides or {}).items():
        if name not in SETTING_TYPES:
            continue
        try:
            setattr(settings, name, coerce_setting(name, value))
        except ValueError as exc:
            problems.append(f"ignored agent kwarg {exc}")
    return settings, problems


def select_model(models_env: str | None, default: str | None, override: str | None = None) -> str:
    """Model name for the requests: the override, else the name in VNPTAI_MODELS ending with "v-pro", else Harbor's.

    The override may be a full name or the end of one of the names in VNPTAI_MODELS (`v-swift`).
    """
    names = [name.strip() for name in (models_env or "").split(",") if name.strip()]
    wanted = (override or "").strip()
    if wanted:
        if wanted in names:
            return wanted
        return next((name for name in names if name.endswith(wanted)), wanted)
    for name in names:
        if name.endswith(PREFERRED_MODEL_SUFFIX):
            return name
    return (default or "").strip() or (names[0] if names else "")


def setup_command(packages: tuple[tuple[str, str], ...] = SETUP_PACKAGES) -> str:
    """Shell script that installs the packages that cannot be imported yet; always exits 0."""
    pairs = ", ".join(f'("{module}", "{pip_name}")' for module, pip_name in packages)
    probe = (f"import importlib.util as u; "
             f"print(\" \".join(p for m, p in ({pairs},) if u.find_spec(m) is None))")
    pip = "python3 -m pip install -q --disable-pip-version-check"
    return "\n".join([
        f"missing=$(python3 -c '{probe}' 2>&1) || {{ echo \"vharness-setup: probe failed: $missing\"; exit 0; }}",
        'if [ -z "$missing" ]; then echo "vharness-setup: all packages present"; exit 0; fi',
        'echo "vharness-setup: installing $missing"',
        f"out=$({pip} $missing 2>&1); rc=$?",
        'case "$out" in *externally-managed*) '
        f"out=$({pip} --break-system-packages $missing 2>&1); rc=$?;; esac",
        'printf "%s\\n" "$out" | tail -n 15',
        'echo "vharness-setup: pip exit code $rc"',
        "exit 0",
    ])


# ---------------------------------------------------------------- the agent

class VAgent(BaseAgent):
    MODEL_CONNECTION = Terminus2.MODEL_CONNECTION
    capabilities = AgentCapabilities(base_url=True)

    def __init__(self, logs_dir: Path, model_name: str | None = None, *args: Any, **kwargs: Any):
        overrides, rest = split_agent_kwargs(kwargs)
        super().__init__(logs_dir, model_name, *args, **rest)
        self.settings, self.settings_problems = build_settings(overrides)
        for problem in self.settings_problems:
            self.logger.warning("vharness: %s", problem)

    @classmethod
    def parse_options(cls, kwargs: dict[str, Any] | None = None, env: Mapping[str, str] | None = None):
        # Harbor checks `reasoning_effort` against a capability flag in the constructor and in the preflight;
        # here it is one of our settings, so Harbor only gets to see the kwargs that are not ours.
        return super().parse_options(split_agent_kwargs(kwargs)[1], env)

    @staticmethod
    def name() -> str:
        return "vharness"

    def version(self) -> str | None:
        return __version__

    async def setup(self, environment) -> None:
        """Best effort: install the Python packages office tasks need. Never fails the trial."""
        lines = [*self.settings_problems]
        try:
            result = await asyncio.wait_for(environment.exec(setup_command(), timeout_sec=SETUP_TIMEOUT_SEC),
                                            timeout=SETUP_TIMEOUT_SEC + 15)
            lines += [f"exit code: {getattr(result, 'return_code', None)}",
                      (getattr(result, "stdout", None) or "").strip(),
                      (getattr(result, "stderr", None) or "").strip()]
        except Exception as exc:
            lines.append(f"setup failed: {type(exc).__name__}: {exc}")
        self._write_log("setup.log", "\n".join(line for line in lines if line))

    async def run(self, instruction: str, environment, context) -> None:
        started_at = time.monotonic()
        report: dict[str, Any] = {"status": "harness_error", "steps": 0, "model": None}
        parts: dict[str, Any] = {}
        try:
            await self._run(instruction, environment, started_at, report, parts)
        except asyncio.CancelledError:      # Harbor's kill at the task timeout
            report["status"] = "cancelled"
            raise
        except Exception as exc:
            if parts.get("in_loop") and type(exc).__name__ in INFRA_ERROR_NAMES:
                report["status"] = "infra_error"    # re-raised by the loop on purpose: the runner reruns the trial
                raise
            self._record_failure(exc, parts)
        finally:
            self._fill_context(context, report, parts, started_at)

    async def _run(self, instruction: str, environment, started_at: float,
                   report: dict[str, Any], parts: dict[str, Any]) -> None:
        # Imported here so that a problem in one of them is logged as this trial's error.
        from .trajectory import Trajectory

        # A trial without trajectory.json is invalid, so the file is there before anything else can fail.
        path = self.logs_dir / TRAJECTORY_NAME
        meta: dict[str, Any] = {"agent": self.name(), "version": __version__}
        parts["trajectory"] = Trajectory(path, meta=meta)

        connection = self.model_connection
        api_key = connection.api_key or ""
        parts["api_key"] = api_key
        settings = dataclasses.replace(self.settings)
        settings.model = select_model(os.environ.get(MODELS_ENV), connection.model_id, settings.model)
        report["model"] = settings.model
        from .screen import screen_mode
        screen = screen_mode(instruction)
        if "/app/output" not in instruction or re.search(r"không (cần|phải) ghi[^.\n]{0,40}(/app/output|ở đó)", instruction, re.IGNORECASE):
            # The result lives in the application only: do not push the model into inventing an output file.
            settings.require_output_on_finish = False
        if not screen:
            settings.progress_nudge_sec = settings.progress_nudge_sec or GENERAL_PROGRESS_NUDGE_SEC
        if screen:
            # Desktop tasks need many short turns: a smaller context and an early reminder to start acting.
            settings.context_budget_tokens = min(settings.context_budget_tokens, DESKTOP_CONTEXT_BUDGET)
            settings.progress_nudge_sec = settings.progress_nudge_sec or DESKTOP_PROGRESS_NUDGE_SEC
        if settings.reasoning_digest_chars == 0:     # not set by the user; a negative value switches it off
            settings.reasoning_digest_chars = DESKTOP_REASONING_DIGEST if screen else GENERAL_REASONING_DIGEST
        # Nothing was recorded yet: start the file again, now knowing the model and the key to keep out of it.
        meta.update(model=settings.model, settings=dataclasses.asdict(settings))
        trajectory = Trajectory(path, meta=meta, secrets=[api_key])
        parts["trajectory"] = trajectory

        from .history import History
        from .llm import LLMClient
        from .tools import Toolbox, tool_specs

        llm = LLMClient(base_url=connection.resolved_base_url, api_key=api_key, settings=settings,
                        started_at=started_at)
        parts["llm"] = llm
        trajectory.add_event("screen", {"mode": screen.mode if screen else None})
        reader = None
        if settings.transcribe_images and settings.image_memory and not screen:
            # Desktop tasks read through `screen`, which is never transcribed, and their time is the tightest.
            from .reader import Reader
            reader = Reader(llm, settings)
        toolbox = Toolbox(environment, settings, scratch_dir=self.logs_dir / "tmp", screen=screen, reader=reader)
        briefing = await self._briefing(environment, instruction, settings)
        trajectory.add_event("briefing", {"chars": len(briefing)})
        system_prompt = SYSTEM_PROMPT if settings.image_memory else SYSTEM_PROMPT.replace(IMAGE_MEMORY_HINT, "")
        if screen:
            system_prompt += SCREEN_PROMPT
        if screen:
            instruction = f"{instruction}\n\n{SCREEN_NOTE_HTTP if screen.mode == 'http' else SCREEN_NOTE_X}"
        history = History(system_prompt, f"{instruction}\n\n{briefing}" if briefing else instruction, settings,
                          image_notes_exist=lambda: bool(getattr(toolbox, "image_notes_written", False)))
        parts["in_loop"] = True
        try:
            result = await run_loop(llm=llm, toolbox=toolbox, history=history, trajectory=trajectory,
                                    settings=settings, tool_specs=tool_specs(screen), started_at=started_at)
        finally:    # also when the runner cancels the trial: no transcription may live on after it
            await self._close(toolbox)
        report.update(status=result.status, steps=result.steps)

    @staticmethod
    async def _close(toolbox) -> None:
        """Let the toolbox stop what it still has running. Never raises; a cancellation still goes through."""
        close = getattr(toolbox, "close", None)
        if not callable(close):
            return
        try:
            await asyncio.wait_for(close(), timeout=CLOSE_TIMEOUT_SEC)
        except Exception:
            pass

    @staticmethod
    async def _briefing(environment: BaseEnvironment, instruction: str, settings: Settings) -> str:
        """Generic survey of /app appended to the instruction, so the model need not spend steps exploring."""
        if settings.briefing_chars <= 0:
            return ""
        try:
            from .briefing import build_briefing
            return await build_briefing(environment, instruction, max_chars=settings.briefing_chars) or ""
        except asyncio.CancelledError:
            raise
        except Exception:
            return ""

    # ------------------------------------------------------------ bookkeeping, none of it may raise

    def _record_failure(self, exc: Exception, parts: dict[str, Any]) -> None:
        try:
            text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        except Exception:
            text = f"{type(exc).__name__}"
        for secret in self._known_secrets(parts):
            text = text.replace(secret, "[REDACTED]")
        try:
            self.logger.error("vharness: run failed: %s", text.strip().splitlines()[-1])
            self._write_log("agent_error.log", text)
            trajectory = parts.get("trajectory")
            if trajectory is not None and not parts.get("in_loop"):   # the loop closes the trajectory itself
                trajectory.add_event("harness_error", text[-2000:])
                trajectory.finish("error", summary=None, usage=None)
        except Exception:
            pass
        self._write_minimal_trajectory(text)

    def _known_secrets(self, parts: dict[str, Any]) -> list[str]:
        """The gateway key, also when the failure came before run() got to read it."""
        found = [parts.get("api_key")]
        try:
            found.append(self.model_connection.api_key)
        except Exception:
            pass
        return [secret for secret in found if isinstance(secret, str) and len(secret) >= 8]

    def _write_minimal_trajectory(self, error_text: str) -> None:
        """Last resort when the trajectory module left no file: a valid, closed trajectory.json written by hand."""
        try:
            path = self.logs_dir / TRAJECTORY_NAME
            if path.exists():
                return
            data = {"schema_version": "vharness-1", "meta": {"agent": self.name(), "version": __version__},
                    "steps": [],
                    "events": [{"kind": "harness_error", "detail": error_text[-2000:], "elapsed_sec": None}],
                    "final": {"status": "error", "summary": None, "usage": None}}
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        except Exception:
            pass

    def _fill_context(self, context, report: dict[str, Any], parts: dict[str, Any], started_at: float) -> None:
        try:
            llm = parts.get("llm")
            context.n_input_tokens = int(getattr(llm, "total_prompt_tokens", 0) or 0)
            context.n_output_tokens = int(getattr(llm, "total_completion_tokens", 0) or 0)
            context.metadata = {
                **(context.metadata or {}),
                "status": report["status"], "steps": report["steps"],
                "calls": int(getattr(llm, "n_calls", 0) or 0), "model": report["model"],
                **self._fallback_metadata(llm),
                "rate_limit_hits": int(getattr(llm, "rate_limit_hits", 0) or 0),
                "wait_sec": round(float(getattr(llm, "wait_sec", 0.0) or 0.0), 1),
                "retries": int(getattr(llm, "retries", 0) or 0),
                "elapsed_sec": round(time.monotonic() - started_at, 1), "harness_version": __version__,
            }
        except Exception:
            pass

    @staticmethod
    def _fallback_metadata(llm) -> dict[str, Any]:
        """When the client switched to the fallback model: `model` is the one that did the work."""
        if getattr(llm, "fallback_used", False) is not True:
            return {}
        at = getattr(llm, "fallback_at_sec", None)
        return {"model": llm.fallback_to, "fallback_from": llm.fallback_from,
                "fallback_at_sec": round(at, 1) if isinstance(at, (int, float)) else None}

    def _write_log(self, name: str, text: str) -> None:
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            (self.logs_dir / name).write_text(text + "\n", encoding="utf-8")
        except Exception:
            pass

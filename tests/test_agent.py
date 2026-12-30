"""Tests of the Harbor agent: kwarg coercion, model selection, and the wiring of run() with fake components.

The sibling modules (llm, tools, history, trajectory) are never imported here: run() imports them lazily, and the
tests put fake modules in `sys.modules` for that moment.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from harbor.models.agent.context import AgentContext

import vharness
from vharness import agent as agent_module
from vharness.agent import (VAgent, build_settings, coerce_setting, select_model, setup_command,
                            split_agent_kwargs)
from vharness.contracts import Settings
from vharness.loop import LoopResult

FAKE_KEY = "test-key-0123456789-not-real"
MODELS = "vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-pro"


# ---------------------------------------------------------------- pure functions

class CoerceSettingTests(unittest.TestCase):
    def test_int_from_string_and_typed_values(self):
        self.assertEqual(coerce_setting("max_steps", "80"), 80)
        self.assertEqual(coerce_setting("max_steps", 80), 80)
        self.assertEqual(coerce_setting("max_steps", 80.0), 80)
        self.assertIs(type(coerce_setting("max_steps", " 80 ")), int)

    def test_int_rejects_fractions_words_and_booleans(self):
        for bad in ("8.5", "many", True, None, ""):
            with self.assertRaises(ValueError, msg=repr(bad)):
                coerce_setting("max_steps", bad)

    def test_float(self):
        self.assertEqual(coerce_setting("deadline_sec", "500"), 500.0)
        self.assertIs(type(coerce_setting("deadline_sec", 500)), float)
        self.assertEqual(coerce_setting("temperature", "0.3"), 0.3)
        with self.assertRaises(ValueError):
            coerce_setting("temperature", "warm")

    def test_bool(self):
        for value in ("true", "True", "1", 1, True, "yes", "on"):
            self.assertIs(coerce_setting("finish_review", value), True, repr(value))
        for value in ("false", "FALSE", "0", 0, False, "no", "off"):
            self.assertIs(coerce_setting("finish_review", value), False, repr(value))
        for bad in ("maybe", "", None, 2):
            with self.assertRaises(ValueError, msg=repr(bad)):
                coerce_setting("finish_review", bad)

    def test_optional_string(self):
        self.assertEqual(coerce_setting("reasoning_effort", "low"), "low")
        for value in ("none", "None", "null", "", "  ", None):
            self.assertIsNone(coerce_setting("reasoning_effort", value), repr(value))

    def test_plain_string(self):
        self.assertEqual(coerce_setting("model", " v-swift "), "v-swift")
        self.assertEqual(coerce_setting("model", 123), "123")
        with self.assertRaises(ValueError):
            coerce_setting("model", None)

    def test_unknown_name(self):
        with self.assertRaises(KeyError):
            coerce_setting("no_such_setting", "1")

    def test_every_setting_has_a_supported_type(self):
        defaults = Settings()
        for name in agent_module.SETTING_TYPES:
            default = getattr(defaults, name)
            self.assertEqual(coerce_setting(name, default), default, name)
            if default is not None:
                self.assertEqual(coerce_setting(name, str(default)), default, name)


class BuildSettingsTests(unittest.TestCase):
    def test_split_keeps_harbor_kwargs_apart(self):
        ours, rest = split_agent_kwargs({"max_steps": "5", "reasoning_effort": "low", "foo": "bar",
                                        "override_setup_timeout_sec": 30})
        self.assertEqual(ours, {"max_steps": "5", "reasoning_effort": "low"})
        self.assertEqual(rest, {"foo": "bar", "override_setup_timeout_sec": 30})
        self.assertEqual(split_agent_kwargs(None), ({}, {}))

    def test_overrides_are_applied_with_the_right_types(self):
        settings, problems = build_settings({"max_steps": "5", "reasoning_effort": "none", "finish_review": "true",
                                             "wrap_up_sec": 300, "model": "v-swift"})
        self.assertEqual(problems, [])
        self.assertEqual((settings.max_steps, settings.reasoning_effort, settings.finish_review,
                          settings.wrap_up_sec, settings.model), (5, None, True, 300.0, "v-swift"))
        self.assertEqual(settings.deadline_sec, Settings().deadline_sec)

    def test_a_bad_value_keeps_the_default_and_is_reported(self):
        settings, problems = build_settings({"max_steps": "many", "temperature": "0.2", "unknown": 1})
        self.assertEqual(settings.max_steps, Settings().max_steps)
        self.assertEqual(settings.temperature, 0.2)
        self.assertEqual(len(problems), 1)
        self.assertIn("max_steps", problems[0])

    def test_no_overrides(self):
        self.assertEqual(build_settings(None), (Settings(), []))


class SelectModelTests(unittest.TestCase):
    def test_prefers_the_v_pro_name_of_the_environment_list(self):
        self.assertEqual(select_model(MODELS, "vnptai-hackathon-2026/v-flash"), "vnptai-hackathon-2026/v-pro")
        self.assertEqual(select_model(" a/v-swift , a/v-pro ,", "a/v-swift"), "a/v-pro")

    def test_falls_back_to_harbors_model(self):
        self.assertEqual(select_model("a/v-flash,a/v-swift", "a/v-flash"), "a/v-flash")
        self.assertEqual(select_model(None, "a/v-swift"), "a/v-swift")
        self.assertEqual(select_model("", "a/v-swift"), "a/v-swift")

    def test_without_harbors_model_takes_the_first_name(self):
        self.assertEqual(select_model("a/v-flash,a/v-swift", None), "a/v-flash")
        self.assertEqual(select_model(None, None), "")

    def test_override_wins(self):
        self.assertEqual(select_model(MODELS, "x", "vnptai-hackathon-2026/v-swift"), "vnptai-hackathon-2026/v-swift")
        self.assertEqual(select_model(MODELS, "x", "v-swift"), "vnptai-hackathon-2026/v-swift")
        self.assertEqual(select_model(MODELS, "x", "other/model"), "other/model")
        self.assertEqual(select_model(MODELS, "x", "  "), "vnptai-hackathon-2026/v-pro")


class SetupCommandTests(unittest.TestCase):
    def test_names_every_package_and_the_pip_call(self):
        command = setup_command()
        for name in ("openpyxl", "python-docx", "pillow", "pypdf"):
            self.assertIn(name, command)
        self.assertIn("python3 -m pip install -q --disable-pip-version-check $missing", command)
        self.assertTrue(command.rstrip().endswith("exit 0"))

    def test_is_valid_shell(self):
        checked = subprocess.run(["bash", "-n", "-c", setup_command()], capture_output=True, text=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_nothing_is_installed_when_everything_imports(self):
        command = setup_command((("json", "should-not-install"), ("os", "nor-this")))
        done = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("all packages present", done.stdout)


# ---------------------------------------------------------------- the agent class against Harbor

class AgentCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.logs_dir = Path(folder.name) / "agent"
        self.logs_dir.mkdir()


class HarborContractTests(AgentCase):
    def test_identity(self):
        made = VAgent(logs_dir=self.logs_dir)
        self.assertEqual(VAgent.name(), "vharness")
        self.assertEqual(made.version(), vharness.__version__)
        self.assertTrue(VAgent.capabilities.base_url)
        self.assertIsNotNone(VAgent.MODEL_CONNECTION)
        self.assertEqual(made.settings, Settings())

    def test_settings_kwargs_and_unknown_kwargs_do_not_break_the_constructor(self):
        made = VAgent(logs_dir=self.logs_dir, model_name="openai/vnptai-hackathon-2026/v-swift",
                      reasoning_effort="low", max_steps=7, finish_review="true", some_unknown_option="x",
                      override_setup_timeout_sec=60)
        self.assertEqual((made.settings.reasoning_effort, made.settings.max_steps, made.settings.finish_review),
                         ("low", 7, True))

    def test_a_bad_setting_is_reported_not_raised(self):
        made = VAgent(logs_dir=self.logs_dir, max_steps="lots")
        self.assertEqual(made.settings.max_steps, Settings().max_steps)
        self.assertEqual(len(made.settings_problems), 1)

    def test_preflight_accepts_our_kwargs(self):
        VAgent.preflight({"reasoning_effort": "low", "max_steps": 7, "whatever": 1}, {})

    def test_connection_comes_from_what_track2_passes(self):
        with mock.patch.dict(os.environ, {"VNPTAI_API_KEY": FAKE_KEY}):
            made = VAgent(logs_dir=self.logs_dir, model_name="openai/vnptai-hackathon-2026/v-swift",
                          base_url="http://gateway.invalid/v1", model_api_key_name="VNPTAI_API_KEY",
                          model_api_format="openai_chat_completions", reasoning_effort="low")
            connection = made.model_connection
            self.assertEqual(connection.resolved_base_url, "http://gateway.invalid/v1")
            self.assertEqual(connection.api_key, FAKE_KEY)
            self.assertEqual(connection.model_id, "vnptai-hackathon-2026/v-swift")


class FakeEnvironment:
    def __init__(self, result=None, error: BaseException | None = None):
        self.result, self.error, self.commands = result, error, []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.commands.append((command, timeout_sec))
        if self.error is not None:
            raise self.error
        return self.result


class SetupTests(AgentCase):
    async def test_runs_the_install_script_and_writes_the_log(self):
        environment = FakeEnvironment(SimpleNamespace(return_code=0, stdout="vharness-setup: all packages present\n",
                                                      stderr=None))
        await VAgent(logs_dir=self.logs_dir).setup(environment)
        self.assertEqual(environment.commands, [(setup_command(), agent_module.SETUP_TIMEOUT_SEC)])
        log = (self.logs_dir / "setup.log").read_text(encoding="utf-8")
        self.assertIn("exit code: 0", log)
        self.assertIn("all packages present", log)

    async def test_a_failing_environment_does_not_fail_setup(self):
        await VAgent(logs_dir=self.logs_dir).setup(FakeEnvironment(error=RuntimeError("no container")))
        self.assertIn("RuntimeError: no container", (self.logs_dir / "setup.log").read_text(encoding="utf-8"))

    async def test_an_unwritable_logs_dir_does_not_fail_setup(self):
        made = VAgent(logs_dir=self.logs_dir / "missing" / "deeper")
        made.logs_dir = Path("/dev/null/cannot-exist")
        await made.setup(FakeEnvironment(SimpleNamespace(return_code=0, stdout="", stderr="")))


# ---------------------------------------------------------------- run() with fake components

class RateLimitError(Exception):
    pass


class _Recorder:
    """Stands in for LLMClient / Toolbox / History / Trajectory: remembers how it was built."""

    built: dict[str, "_Recorder"] = {}
    order: list[str] = []

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        self.events, self.finishes = [], []
        self.total_prompt_tokens, self.total_completion_tokens, self.n_calls = 1200, 34, 5
        self.rate_limit_hits, self.wait_sec, self.retries = 6, 123.456, 8
        _Recorder.built[type(self).__name__] = self
        _Recorder.order.append(type(self).__name__)

    def add_event(self, kind, detail=None, *, elapsed_sec=None):
        self.events.append((kind, detail))

    def finish(self, status, *, summary=None, usage=None):
        self.finishes.append(status)


def _fake_modules(**replaced) -> dict[str, types.ModuleType]:
    classes = {name: replaced.get(name, type(name, (_Recorder,), {}))
               for name in ("LLMClient", "Toolbox", "History", "Trajectory")}
    modules = {"vharness.llm": types.ModuleType("vharness.llm"), "vharness.tools": types.ModuleType("vharness.tools"),
               "vharness.history": types.ModuleType("vharness.history"),
               "vharness.trajectory": types.ModuleType("vharness.trajectory")}
    modules["vharness.llm"].LLMClient = classes["LLMClient"]
    modules["vharness.tools"].Toolbox = classes["Toolbox"]
    modules["vharness.tools"].TOOL_SPECS = [{"type": "function", "function": {"name": "run_shell"}}]
    modules["vharness.tools"].tool_specs = lambda screen=None: (
        modules["vharness.tools"].TOOL_SPECS + ([{"type": "function", "function": {"name": "screen"}}] if screen else []))
    modules["vharness.history"].History = classes["History"]
    modules["vharness.trajectory"].Trajectory = classes["Trajectory"]
    return modules


class _Agent(VAgent):
    model_connection = SimpleNamespace(model_id="vnptai-hackathon-2026/v-flash",
                                       resolved_base_url="http://gateway.invalid/v1", api_key=FAKE_KEY)


class _NoConnectionAgent(VAgent):
    """Reviewer scenario r10: the key variable is missing, so Harbor cannot resolve the connection."""

    @property
    def model_connection(self):
        _Recorder.order.append("model_connection")
        raise RuntimeError("Environment variable 'VNPTAI_API_KEY' selected by --api-key-name is not set")


class RunTests(AgentCase):
    def setUp(self):
        super().setUp()
        _Recorder.built = {}
        _Recorder.order = []
        self.loop_calls: list[dict] = []
        self.loop_outcome: object = LoopResult(status="finished", steps=4, summary="xong")
        self.context = AgentContext()
        self.environment = FakeEnvironment()

    async def fake_loop(self, **kwargs):
        self.loop_calls.append(kwargs)
        if isinstance(self.loop_outcome, BaseException):
            raise self.loop_outcome
        return self.loop_outcome

    async def run_agent(self, *, modules=None, models=MODELS, agent_class=_Agent, **agent_kwargs):
        made = agent_class(logs_dir=self.logs_dir, **agent_kwargs)
        with mock.patch.dict(sys.modules, modules or _fake_modules()), \
                mock.patch.dict(os.environ, {"VNPTAI_MODELS": models}), \
                mock.patch.object(agent_module, "run_loop", self.fake_loop):
            await made.run("Hãy lập bảng lương.", self.environment, self.context)
        return made

    async def test_builds_the_components_and_runs_the_loop(self):
        await self.run_agent(max_steps="9")
        built = _Recorder.built
        settings = built["LLMClient"].kwargs["settings"]
        self.assertEqual(settings.model, "vnptai-hackathon-2026/v-pro")
        self.assertEqual(settings.max_steps, 9)
        self.assertEqual(built["LLMClient"].kwargs["base_url"], "http://gateway.invalid/v1")
        self.assertEqual(built["LLMClient"].kwargs["api_key"], FAKE_KEY)
        self.assertEqual(built["Toolbox"].args, (self.environment, settings))
        self.assertEqual(built["Toolbox"].kwargs, {"scratch_dir": self.logs_dir / "tmp", "screen": None, "reader": None})
        self.assertEqual(built["History"].args, (agent_module.SYSTEM_PROMPT, "Hãy lập bảng lương.", settings))
        self.assertEqual(built["Trajectory"].args, (self.logs_dir / "trajectory.json",))
        self.assertEqual(built["Trajectory"].kwargs["secrets"], [FAKE_KEY])
        self.assertEqual(built["Trajectory"].kwargs["meta"]["model"], "vnptai-hackathon-2026/v-pro")
        self.assertNotIn(FAKE_KEY, repr(built["Trajectory"].kwargs["meta"]))

        (call,) = self.loop_calls
        self.assertIs(call["llm"], built["LLMClient"])
        self.assertIs(call["toolbox"], built["Toolbox"])
        self.assertIs(call["history"], built["History"])
        self.assertIs(call["trajectory"], built["Trajectory"])
        self.assertIs(call["settings"], settings)
        self.assertEqual(call["tool_specs"], [{"type": "function", "function": {"name": "run_shell"}}])
        self.assertIsInstance(call["started_at"], float)

    async def test_context_gets_tokens_and_metadata(self):
        await self.run_agent()
        self.assertEqual((self.context.n_input_tokens, self.context.n_output_tokens), (1200, 34))
        metadata = self.context.metadata
        self.assertEqual((metadata["status"], metadata["steps"], metadata["calls"], metadata["model"]),
                         ("finished", 4, 5, "vnptai-hackathon-2026/v-pro"))
        self.assertEqual((metadata["rate_limit_hits"], metadata["wait_sec"], metadata["retries"]), (6, 123.5, 8))

    async def test_metadata_names_the_model_that_did_the_work(self):
        await self.run_agent()
        self.assertNotIn("fallback_from", self.context.metadata)
        self.assertIsInstance(_Recorder.built["LLMClient"].kwargs["started_at"], float)

        class Switched(_Recorder):      # the client after `Settings.fallback_model` came into use
            fallback_used = True
            fallback_from, fallback_to = "vnptai-hackathon-2026/v-pro", "vnptai-hackathon-2026/v-swift"
            fallback_at_sec = 131.26

        await self.run_agent(modules=_fake_modules(LLMClient=Switched))
        metadata = self.context.metadata
        self.assertEqual((metadata["model"], metadata["fallback_from"], metadata["fallback_at_sec"]),
                         ("vnptai-hackathon-2026/v-swift", "vnptai-hackathon-2026/v-pro", 131.3))
        self.assertEqual(metadata["status"], "finished")

    async def test_fallback_settings_are_agent_kwargs(self):
        await self.run_agent(fallback_model="v-swift", fallback_after_sec="90", repeat_error_hint="false",
                             reading_digest_chars="0")
        settings = _Recorder.built["LLMClient"].kwargs["settings"]
        self.assertEqual((settings.fallback_model, settings.fallback_after_sec, settings.repeat_error_hint,
                          settings.reading_digest_chars), ("v-swift", 90.0, False, 0))
        await self.run_agent()
        settings = _Recorder.built["LLMClient"].kwargs["settings"]
        self.assertEqual((settings.fallback_model, settings.fallback_after_sec, settings.repeat_error_hint,
                          settings.reading_digest_chars), ("", 120.0, True, 1500))     # the fallback is opt-in

    async def test_every_status_the_loop_returns_is_a_normal_return(self):
        # reviewer scenario r1b: a trial that ends in an exception scores nothing, so only what the loop itself
        # re-raises may leave run(); "deadline" and "error" are results like any other
        for status in ("deadline", "error", "max_steps"):
            with self.subTest(status=status):
                self.loop_outcome = LoopResult(status=status, steps=12, summary=None)
                await self.run_agent()
                self.assertEqual((self.context.metadata["status"], self.context.metadata["steps"]), (status, 12))
                self.assertFalse((self.logs_dir / "agent_error.log").exists())

    async def test_trajectory_exists_before_the_connection_is_read(self):
        await self.run_agent(agent_class=_NoConnectionAgent)
        self.assertEqual(_Recorder.order[:2], ["Trajectory", "model_connection"])
        trajectory = _Recorder.built["Trajectory"]
        self.assertEqual(trajectory.args, (self.logs_dir / "trajectory.json",))
        self.assertEqual(trajectory.finishes, ["error"])
        self.assertEqual(trajectory.events[0][0], "harness_error")
        self.assertIn("VNPTAI_API_KEY", trajectory.events[0][1])
        self.assertEqual(self.loop_calls, [])
        self.assertEqual(self.context.metadata["status"], "harness_error")

    async def test_the_trajectory_that_records_the_run_knows_the_key(self):
        await self.run_agent()
        self.assertEqual(_Recorder.order[:2], ["Trajectory", "Trajectory"])     # first without, then with the key
        self.assertIs(self.loop_calls[0]["trajectory"], _Recorder.built["Trajectory"])
        self.assertEqual(self.loop_calls[0]["trajectory"].kwargs["secrets"], [FAKE_KEY])

    async def test_a_minimal_trajectory_is_written_by_hand_when_the_module_is_unusable(self):
        class BrokenTrajectory:
            def __init__(self, *args, **kwargs):
                raise OSError(f"disk full, key {FAKE_KEY}")

        for name, modules in (("missing", {**_fake_modules(), "vharness.trajectory": None}),
                              ("broken", _fake_modules(Trajectory=BrokenTrajectory))):
            with self.subTest(module=name):
                path = self.logs_dir / "trajectory.json"
                path.unlink(missing_ok=True)
                await self.run_agent(modules=modules)
                raw = path.read_text(encoding="utf-8")
                data = json.loads(raw)
                self.assertEqual(data["final"]["status"], "error")
                self.assertEqual(data["steps"], [])
                self.assertEqual(data["events"][0]["kind"], "harness_error")
                self.assertNotIn(FAKE_KEY, raw)
                self.assertEqual(self.context.metadata["status"], "harness_error")

    async def test_an_existing_trajectory_is_not_overwritten_by_the_hand_written_one(self):
        (self.logs_dir / "trajectory.json").write_text('{"written": "by the real module"}', encoding="utf-8")
        self.loop_outcome = RuntimeError("unexpected")
        await self.run_agent()
        self.assertEqual(json.loads((self.logs_dir / "trajectory.json").read_text()), {"written": "by the real module"})

    async def test_model_kwarg_overrides_the_choice(self):
        await self.run_agent(model="v-swift")
        self.assertEqual(_Recorder.built["LLMClient"].kwargs["settings"].model, "vnptai-hackathon-2026/v-swift")

    async def test_settings_of_the_agent_are_not_changed_by_a_run(self):
        made = await self.run_agent()
        self.assertEqual(made.settings.model, "")

    async def test_falls_back_to_harbors_model_without_a_v_pro_name(self):
        await self.run_agent(models="a/v-flash,a/v-swift")
        self.assertEqual(self.context.metadata["model"], "vnptai-hackathon-2026/v-flash")

    async def test_cancellation_goes_through_and_tokens_survive(self):
        self.loop_outcome = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.run_agent()
        self.assertEqual((self.context.n_input_tokens, self.context.n_output_tokens), (1200, 34))
        self.assertEqual(self.context.metadata["status"], "cancelled")

    async def test_gateway_error_reraised_by_the_loop_goes_through(self):
        self.loop_outcome = RateLimitError("429")
        with self.assertRaises(RateLimitError) as caught:
            await self.run_agent()
        self.assertIs(caught.exception, self.loop_outcome)
        self.assertEqual(self.context.metadata["status"], "infra_error")
        self.assertEqual(self.context.n_input_tokens, 1200)

    async def test_any_other_exception_is_caught_and_logged(self):
        self.loop_outcome = RuntimeError(f"unexpected, key {FAKE_KEY}")
        await self.run_agent()
        self.assertEqual(self.context.metadata["status"], "harness_error")
        log = (self.logs_dir / "agent_error.log").read_text(encoding="utf-8")
        self.assertIn("RuntimeError", log)
        self.assertNotIn(FAKE_KEY, log)

    async def test_a_component_that_cannot_be_built_does_not_escape_and_closes_the_trajectory(self):
        class BrokenClient:
            def __init__(self, **kwargs):
                raise RateLimitError("raised outside the loop: not a deliberate re-raise")

        await self.run_agent(modules=_fake_modules(LLMClient=BrokenClient))
        self.assertEqual(self.loop_calls, [])
        self.assertEqual(self.context.metadata["status"], "harness_error")
        self.assertEqual((self.context.n_input_tokens, self.context.n_output_tokens), (0, 0))
        trajectory = _Recorder.built["Trajectory"]
        self.assertEqual(trajectory.finishes, ["error"])
        self.assertEqual(trajectory.events[0][0], "harness_error")
        self.assertTrue((self.logs_dir / "agent_error.log").is_file())

    async def test_a_missing_module_does_not_escape(self):
        modules = _fake_modules()
        modules["vharness.llm"] = None          # importing it raises ImportError
        await self.run_agent(modules=modules)
        self.assertEqual(self.context.metadata["status"], "harness_error")
        self.assertEqual(_Recorder.built["Trajectory"].finishes, ["error"])


if __name__ == "__main__":
    unittest.main()


class ScreenWiringTests(RunTests):
    """A task whose instruction describes a desktop gets the `screen` tool and the desktop part of the prompt."""

    async def test_desktop_instruction_adds_the_tool_and_the_prompt(self):
        made = _Agent(logs_dir=self.logs_dir)
        instruction = "Màn hình ảo đã chạy sẵn (`DISPLAY=:99`, 1280x800). Dùng `xdotool` để thao tác."
        with mock.patch.dict(sys.modules, _fake_modules()), \
                mock.patch.dict(os.environ, {"VNPTAI_MODELS": MODELS}), \
                mock.patch.object(agent_module, "run_loop", self.fake_loop):
            await made.run(instruction, self.environment, self.context)
        built = _Recorder.built
        self.assertEqual(built["Toolbox"].kwargs["screen"].mode, "x")
        self.assertEqual(built["History"].args[0], agent_module.SYSTEM_PROMPT + agent_module.SCREEN_PROMPT)
        self.assertEqual([spec["function"]["name"] for spec in self.loop_calls[0]["tool_specs"]], ["run_shell", "screen"])


DESKTOP_INSTRUCTION = "Màn hình ảo đã chạy sẵn (`DISPLAY=:99`, 1280x800). Dùng `xdotool` để thao tác. Ghi /app/output/a.json."


class ImageMemoryWiringTests(RunTests):
    """Defaults that depend on the kind of task, and the optional reader."""

    async def run_with(self, instruction="Hãy lập bảng lương, ghi /app/output/luong.json.", modules=None, **agent_kwargs):
        made = _Agent(logs_dir=self.logs_dir, **agent_kwargs)
        with mock.patch.dict(sys.modules, modules or _fake_modules()), \
                mock.patch.dict(os.environ, {"VNPTAI_MODELS": MODELS}), \
                mock.patch.object(agent_module, "run_loop", self.fake_loop):
            await made.run(instruction, self.environment, self.context)
        return self.loop_calls[-1]["settings"]

    async def test_every_task_keeps_a_digest_of_the_reasoning(self):
        self.assertEqual((await self.run_with()).reasoning_digest_chars, agent_module.GENERAL_REASONING_DIGEST)
        self.assertEqual((await self.run_with(DESKTOP_INSTRUCTION)).reasoning_digest_chars,
                         agent_module.DESKTOP_REASONING_DIGEST)
        self.assertEqual((agent_module.GENERAL_REASONING_DIGEST, agent_module.DESKTOP_REASONING_DIGEST), (600, 500))

    async def test_the_digest_the_user_set_is_kept_and_a_negative_one_is_off(self):
        for instruction in ("Hãy lập bảng lương.", DESKTOP_INSTRUCTION):
            self.assertEqual((await self.run_with(instruction, reasoning_digest_chars="250")).reasoning_digest_chars, 250)
            self.assertEqual((await self.run_with(instruction, reasoning_digest_chars="-1")).reasoning_digest_chars, -1)

    async def test_no_reader_unless_asked_for(self):
        modules = {**_fake_modules(), "vharness.reader": None}      # importing it would fail
        await self.run_with(modules=modules)
        self.assertIsNone(_Recorder.built["Toolbox"].kwargs["reader"])
        self.assertEqual(self.context.metadata["status"], "finished")

    async def test_transcribe_images_builds_the_reader_for_the_toolbox(self):
        modules = _fake_modules()
        modules["vharness.reader"] = types.ModuleType("vharness.reader")
        modules["vharness.reader"].Reader = type("Reader", (_Recorder,), {})
        settings = await self.run_with(modules=modules, transcribe_images="true")
        built = _Recorder.built
        self.assertEqual(built["Reader"].args, (built["LLMClient"], settings))
        self.assertIs(built["Toolbox"].kwargs["reader"], built["Reader"])
        # Not without the image memory (transcripts live in it), and never for a desktop task.
        for instruction, kwargs in (("Hãy lập bảng lương.", {"image_memory": "false"}), (DESKTOP_INSTRUCTION, {})):
            _Recorder.built = {}
            await self.run_with(instruction, modules=modules, transcribe_images="true", **kwargs)
            self.assertNotIn("Reader", _Recorder.built)
            self.assertIsNone(_Recorder.built["Toolbox"].kwargs["reader"])

    async def test_the_history_learns_from_the_toolbox_whether_the_notes_file_exists(self):
        await self.run_with()
        asks = _Recorder.built["History"].kwargs["image_notes_exist"]
        self.assertFalse(asks())                                    # this fake toolbox does not say
        _Recorder.built["Toolbox"].image_notes_written = True
        self.assertTrue(asks())

    async def test_the_toolbox_is_closed_however_the_loop_ends(self):
        closed = []

        class ClosingToolbox(_Recorder):
            async def close(self):
                closed.append(type(test.loop_outcome).__name__)
                if isinstance(test.loop_outcome, LoopResult) and test.loop_outcome.status == "error":
                    raise RuntimeError("close failed")

        test = self
        modules = _fake_modules(Toolbox=ClosingToolbox)
        for outcome, raised in ((LoopResult("finished", 3, "xong"), None), (LoopResult("error", 1, None), None),
                                (asyncio.CancelledError(), asyncio.CancelledError), (RateLimitError("429"), RateLimitError),
                                (RuntimeError("bug"), None)):
            self.loop_outcome = outcome
            if raised:
                with self.assertRaises(raised):
                    await self.run_with(modules=modules)
            else:
                await self.run_with(modules=modules)
        self.assertEqual(closed, ["LoopResult", "LoopResult", "CancelledError", "RateLimitError", "RuntimeError"])
        self.assertEqual(self.context.metadata["status"], "harness_error")     # the last one; a failed close is not

    async def test_the_prompt_mentions_the_notes_file_only_with_the_memory_on(self):
        from vharness.contracts import IMAGE_NOTES_FILE
        from vharness.prompts import IMAGE_MEMORY_HINT
        self.assertEqual(agent_module.SYSTEM_PROMPT.count(IMAGE_MEMORY_HINT), 1)
        self.assertEqual(agent_module.SYSTEM_PROMPT.count(IMAGE_NOTES_FILE), 1)
        self.assertNotIn("{image_memory_hint}", agent_module.SYSTEM_PROMPT)
        self.assertLess(len(IMAGE_MEMORY_HINT), 250)                # resent with every model call
        await self.run_with()
        self.assertEqual(_Recorder.built["History"].args[0], agent_module.SYSTEM_PROMPT)
        await self.run_with(image_memory="false")
        self.assertNotIn(IMAGE_NOTES_FILE, _Recorder.built["History"].args[0])
        await self.run_with(DESKTOP_INSTRUCTION, image_memory="false")
        prompt = _Recorder.built["History"].args[0]
        self.assertTrue(prompt.endswith(agent_module.SCREEN_PROMPT))
        self.assertNotIn(IMAGE_NOTES_FILE, prompt)

    async def test_new_settings_and_their_defaults(self):
        defaults = Settings()
        self.assertEqual((defaults.image_memory, defaults.image_note_chars, defaults.output_gate_sec,
                          defaults.reasoning_digest_chars), (True, 1500, 300.0, 0))
        self.assertEqual((defaults.transcribe_images, defaults.transcribe_model, defaults.transcribe_max_tokens,
                          defaults.transcribe_effort, defaults.transcribe_timeout_sec,
                          defaults.transcribe_min_time_left_sec), (False, "", 2000, "low", 30.0, 150.0))
        settings, problems = build_settings({"image_memory": "false", "output_gate_sec": "0", "image_note_chars": "800",
                                             "transcribe_images": "1", "transcribe_effort": "none"})
        self.assertEqual(problems, [])
        self.assertEqual((settings.image_memory, settings.output_gate_sec, settings.image_note_chars,
                          settings.transcribe_images, settings.transcribe_effort), (False, 0.0, 800, True, None))

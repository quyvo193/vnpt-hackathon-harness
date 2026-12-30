"""Writes trajectory.json after every step. No public method raises: a logging failure must not kill a task."""
from __future__ import annotations

import asyncio
import base64
import functools
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

from .contracts import LLMResponse, ToolCall, ToolResult

SCHEMA_VERSION = "vharness-1"
_REDACTED = "[REDACTED]"
_MIN_SECRET_LEN = 8
_MAX_DEPTH = 20
_DATA_URL = re.compile(r"data:[\w.+/-]*(?:;[\w.+=-]+)*;base64,[A-Za-z0-9+/=_-]+")


def _never_raise(method):
    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        try:
            method(*args, **kwargs)
        except (asyncio.CancelledError, KeyboardInterrupt):
            raise
        except BaseException:
            pass

    return wrapper


def _safe_repr(value) -> str:
    try:
        return repr(value)
    except Exception:
        return f"<unrepresentable {type(value).__name__}>"


class Trajectory:
    @_never_raise
    def __init__(self, path: Path, *, meta: dict | None = None, secrets: Iterable[str] = (),
                 max_text_chars: int = 20000):
        self._path = None
        self._secrets: list[str] = []
        self._max_chars = max_text_chars
        self._data = {"schema_version": SCHEMA_VERSION, "meta": {}, "steps": [], "events": [], "final": None}
        self._path = Path(path)
        try:
            found = {s for s in secrets if isinstance(s, str) and len(s) >= _MIN_SECRET_LEN}
        except TypeError:
            found = set()
        self._secrets = sorted(found, key=len, reverse=True)
        self._data["meta"] = self._clean(meta or {})
        self._write()

    @_never_raise
    def add_step(self, *, response: LLMResponse | None, tool_results: Sequence[tuple[ToolCall, ToolResult]] = (),
                 elapsed_sec: float, note: str | None = None) -> None:
        def get(name):
            return getattr(response, name, None)

        calls, results = [], []
        for call in self._items(get("tool_calls")):
            arguments = getattr(call, "arguments", None)
            if arguments is None:
                arguments = getattr(call, "raw_arguments", None)
            calls.append({"id": getattr(call, "id", None), "name": getattr(call, "name", None),
                          "arguments": arguments})
        for pair in self._items(tool_results):
            try:
                call, result = pair
            except (TypeError, ValueError):
                call, result = None, pair
            results.append({
                "tool_call_id": getattr(call, "id", None),
                "name": getattr(call, "name", None),
                "text": getattr(result, "text", _safe_repr(result)),
                "images": [_describe_image(url) for url in self._items(getattr(result, "images", None))],
            })
        self._data["steps"].append(self._clean({
            "step": len(self._data["steps"]) + 1,
            "elapsed_sec": elapsed_sec,
            "response_id": get("id"),
            "model": get("model"),
            "content": get("content"),
            "reasoning": get("reasoning"),
            "tool_calls": calls,
            "finish_reason": get("finish_reason"),
            "usage": {"prompt_tokens": get("prompt_tokens"), "completion_tokens": get("completion_tokens")},
            "tool_results": results,
            "note": note,
        }))
        self._write()

    @_never_raise
    def add_event(self, kind: str, detail=None, *, elapsed_sec: float | None = None) -> None:
        self._data["events"].append(self._clean({"kind": kind, "detail": detail, "elapsed_sec": elapsed_sec}))
        self._write()

    @_never_raise
    def finish(self, status: str, *, summary: str | None = None, usage: dict | None = None) -> None:
        self._data["final"] = self._clean({"status": status, "summary": summary, "usage": usage})
        self._write()

    @staticmethod
    def _items(value) -> list:
        try:
            return list(value or ())
        except Exception:
            return []

    def _redact(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, _REDACTED)
        return text

    def _text(self, text: str) -> str:
        # Redact before truncating, so a cut can never leave half a secret behind.
        text = self._redact(str.__str__(text).encode("utf-8", "replace").decode("utf-8"))
        text = _DATA_URL.sub(lambda m: f"<data url, {len(m.group())} chars omitted>", text)
        if len(text) > self._max_chars:
            head = self._max_chars // 2
            tail = self._max_chars - head
            cut = len(text) - head - tail
            text = f"{text[:head]}\n...[{cut} characters cut]...\n{text[len(text) - tail:]}"
        return text

    def _clean(self, value, depth: int = 0):
        """A redacted, truncated, JSON-serialisable snapshot of `value`."""
        try:
            if value is None or isinstance(value, bool):
                return value
            if isinstance(value, str):
                return self._text(value)
            if isinstance(value, (int, float)) and math.isfinite(value):
                number = int.__repr__(value) if isinstance(value, int) else float.__repr__(value)
                return value if self._redact(number) == number else _REDACTED
            if depth < _MAX_DEPTH:
                if isinstance(value, dict):
                    return {self._text(k if isinstance(k, str) else _safe_repr(k)): self._clean(v, depth + 1)
                            for k, v in value.items()}
                if isinstance(value, (list, tuple, set, frozenset)):
                    return [self._clean(v, depth + 1) for v in value]
        except Exception:
            pass
        return self._text(_safe_repr(value))

    def _serialise(self) -> str:
        text = json.dumps(self._data, ensure_ascii=False, indent=1, allow_nan=False)
        redacted = text
        for secret in self._secrets:    # last line of defence, on the exact text that reaches the disk
            redacted = redacted.replace(json.dumps(secret, ensure_ascii=False)[1:-1], _REDACTED)
        if redacted != text:
            try:
                json.loads(redacted)
            except ValueError:
                # A secret matched across JSON syntax: losing detail beats leaking or writing a broken file.
                redacted = json.dumps({"schema_version": SCHEMA_VERSION, "meta": {}, "steps": [], "events": [],
                                       "final": None})
        return redacted

    def _write(self) -> None:
        payload = self._serialise().encode("utf-8")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._path.parent, prefix=".trajectory-", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                os.fchmod(f.fileno(), 0o644)    # mkstemp gives 0600; the host must be able to read it
                f.write(payload)
            os.replace(tmp, self._path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


def _describe_image(url) -> dict:
    payload = str(url).partition(",")[2] or str(url)
    try:
        data = base64.b64decode(payload, validate=True)
    except ValueError:
        data = payload.encode("utf-8", "replace")
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()[:16]}

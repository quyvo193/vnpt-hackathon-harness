import asyncio
import base64
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from vharness.contracts import LLMResponse, ToolCall, ToolResult
from vharness.trajectory import Trajectory

KEY = "sk-test-SECRET-0123456789"


def response(content="Xin chào", calls=(), reasoning="nghĩ"):
    return LLMResponse(id="chatcmpl-9", model="x/v-pro", content=content, reasoning=reasoning,
                       tool_calls=list(calls), finish_reason="tool_calls", prompt_tokens=7,
                       completion_tokens=2, message={})


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "deep" / "er" / "trajectory.json"

    def read(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def test_exists_after_construction(self):
        Trajectory(self.path, meta={"task": "t"})
        self.assertEqual(self.read(), {"schema_version": "vharness-1", "meta": {"task": "t"},
                                       "steps": [], "events": [], "final": None})
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o644)

    def test_step_event_finish(self):
        t = Trajectory(self.path)
        good = ToolCall("a", "sh", {"command": "ls"}, '{"command": "ls"}')
        bad = ToolCall("b", "sh", None, "{oops")
        png = b"\x89PNG fake image bytes"
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        t.add_step(response=response(calls=[good, bad]), elapsed_sec=1.5, note="n",
                   tool_results=[(good, ToolResult("kết quả", images=[url]))])
        self.assertEqual(self.read()["steps"][0], {
            "step": 1, "elapsed_sec": 1.5, "response_id": "chatcmpl-9", "model": "x/v-pro",
            "content": "Xin chào", "reasoning": "nghĩ",
            "tool_calls": [{"id": "a", "name": "sh", "arguments": {"command": "ls"}},
                           {"id": "b", "name": "sh", "arguments": "{oops"}],
            "finish_reason": "tool_calls", "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            "tool_results": [{"tool_call_id": "a", "name": "sh", "text": "kết quả",
                              "images": [{"bytes": len(png), "sha256": hashlib.sha256(png).hexdigest()[:16]}]}],
            "note": "n"})
        self.assertIn("kết quả", self.path.read_text(encoding="utf-8"))

        t.add_step(response=None, elapsed_sec=2, note="llm failed")
        step = self.read()["steps"][1]
        self.assertEqual((step["step"], step["response_id"], step["tool_calls"], step["note"]),
                         (2, None, [], "llm failed"))
        t.add_event("compact", {"dropped": 3}, elapsed_sec=3)
        self.assertEqual(self.read()["events"], [{"kind": "compact", "detail": {"dropped": 3}, "elapsed_sec": 3}])
        t.finish("done", summary="ok", usage={"calls": 1})
        self.assertEqual(self.read()["final"], {"status": "done", "summary": "ok", "usage": {"calls": 1}})

    def test_no_base64_anywhere(self):
        payload = base64.b64encode(b"z" * 300).decode()
        url = "data:image/png;base64," + payload
        t = Trajectory(self.path)
        t.add_event("e", {"messages": [{"url": url}], "text": f"see {url} here"})
        self.assertNotIn(payload[:40], self.path.read_text())

    def test_truncation(self):
        t = Trajectory(self.path, max_text_chars=100)
        t.add_step(response=response(content="H" * 200 + "T" * 200), elapsed_sec=0)
        text = self.read()["steps"][0]["content"]
        self.assertTrue(text.startswith("H" * 50) and text.endswith("T" * 50))
        self.assertIn("300 characters", text)

    def test_redaction_everywhere(self):
        odd = 'pa"ss\\word\nline'
        t = Trajectory(self.path, meta={KEY: [KEY, {"k": f"x{KEY}y"}]}, secrets=[KEY, odd, "short", "", None])
        call = ToolCall("a", "sh", {KEY: KEY}, "")
        t.add_step(response=response(content=f"{KEY} {odd} short", calls=[call]), elapsed_sec=0,
                   tool_results=[(call, ToolResult(KEY))], note=KEY)
        t.add_event(KEY, ValueError(KEY))
        t.finish(KEY, summary=KEY, usage={KEY: 1})
        raw = self.path.read_text()
        self.assertNotIn(KEY, raw)
        self.assertNotIn("word", raw)
        self.assertIn("[REDACTED]", raw)
        self.assertEqual(self.read()["steps"][0]["content"], "[REDACTED] [REDACTED] short")

    def test_redaction_before_truncation_and_numbers(self):
        t = Trajectory(self.path, secrets=[KEY, "123456789"], max_text_chars=40)
        t.add_event("e", ["a" * 15 + KEY + "b" * 60, 123456789, "\n123456789"])
        raw = self.path.read_text()
        self.assertNotIn("SECRET", raw)
        self.assertNotIn("sk-te", raw)
        self.assertNotIn("123456789", raw)
        self.assertEqual(len(self.read()["events"]), 1)

    def test_odd_values_never_raise(self):
        class Bad:
            def __repr__(self):
                raise RuntimeError("no")

        loop = []
        loop.append(loop)
        t = Trajectory(self.path, meta={"o": object(), "b": Bad(), "l": loop, (1, 2): float("nan"),
                                        "s": "\ud800", "p": Path("/x")}, secrets=12345)
        t.add_event("e", {1, 2})
        t.add_step(response=object(), elapsed_sec="?", tool_results=[None, 5])
        t.add_step(response=None, elapsed_sec=1, tool_results=7)
        t.finish("x", usage=Bad())
        data = self.read()
        self.assertEqual(len(data["steps"]), 2)
        self.assertIn("object object", data["meta"]["o"])
        self.assertNotIn("NaN", self.path.read_text())

    def test_write_failure_is_swallowed_and_atomic(self):
        t = Trajectory(self.path)
        t.add_event("first")
        before = self.path.read_text()
        with mock.patch("os.replace", side_effect=OSError(28, "disk full")):
            t.add_event("second")
        self.assertEqual(self.path.read_text(), before)
        self.assertEqual(os.listdir(self.path.parent), ["trajectory.json"])
        t.add_event("third")
        self.assertEqual([e["kind"] for e in self.read()["events"]], ["first", "second", "third"])

    def test_unwritable_path(self):
        blocker = self.dir / "file"
        blocker.write_text("x")
        t = Trajectory(blocker / "trajectory.json")
        t.add_event("e")
        t.finish("x")

    def test_cancel_propagates(self):
        t = Trajectory(self.path)
        for error in (asyncio.CancelledError, KeyboardInterrupt):
            with mock.patch("os.replace", side_effect=error):
                with self.assertRaises(error):
                    t.add_event("e")


if __name__ == "__main__":
    unittest.main()

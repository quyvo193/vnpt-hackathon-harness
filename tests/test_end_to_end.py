"""The real History, Toolbox and loop together; only the model and the container are faked."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.test_loop import FakeClock, FakeLLM, FakeTrajectory, call, finish_call, response
from tests.test_tools import LocalEnv
from vharness.contracts import Settings
from vharness.history import IMAGE_DROPPED_NOTED, History
from vharness.loop import run_loop
from vharness.tools import TOOL_SPECS, Toolbox

READING = "Hoá đơn số 00124, tổng 1.250.000 đ, người ký Đỗ Văn A."


def thinking(*calls, reasoning: str):
    """A reply as V Pro gives it: no content, everything in the reasoning."""
    reply = response(*calls)
    reply.reasoning = reply.message["reasoning_content"] = reasoning
    return reply


def images(message) -> int:
    return sum(part["type"] == "image_url" for part in message["content"]) if isinstance(message["content"], list) else 0


def text_of(message) -> str:
    content = message["content"]
    return content if isinstance(content, str) else "\n".join(part.get("text") or "" for part in content)


class ImageComesBackWithItsNoteTest(unittest.IsolatedAsyncioTestCase):
    async def test_an_image_dropped_from_the_context_is_sent_again_with_the_earlier_reading(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name).resolve()
        notes = root / "notes.md"
        patcher = patch("vharness.tools.IMAGE_NOTES_FILE", str(notes))
        patcher.start()
        self.addCleanup(patcher.stop)
        scan = str(root / "hoá đơn.png")
        Path(scan).write_text("IMG")
        settings = Settings(max_images_in_context=2, reasoning_digest_chars=600, require_output_on_finish=False)
        clock, log = FakeClock(), []
        llm = FakeLLM([
            thinking(call("v1", "view_image", path=scan), reasoning="Xem hoá đơn trước."),
            thinking(call("v2", "view_image", path=scan, max_side=640), call("v3", "view_image", path=scan, max_side=320),
                     reasoning=READING),
            thinking(call("v4", "view_image", path=scan), reasoning="Ảnh đầu đã bị lược, xem lại."),
            thinking(finish_call(), reasoning="Xong."),
        ], clock=clock, log=log)
        toolbox = Toolbox(LocalEnv(root), settings, scratch_dir=root / "scratch")
        history = History("SYS", "Đọc hoá đơn.", settings, image_notes_exist=lambda: toolbox.image_notes_written)
        trajectory = FakeTrajectory(log=log)

        result = await run_loop(llm=llm, toolbox=toolbox, history=history, trajectory=trajectory, settings=settings,
                                tool_specs=TOOL_SPECS, clock=clock, started_at=clock.now)

        self.assertEqual(result.status, "finished", trajectory.events)
        third, fourth = llm.calls[2]["messages"], llm.calls[3]["messages"]
        # Before the third reply the first picture has made room for the two newer ones.
        first_view = next(m for m in third if m.get("tool_call_id") == "v1")
        self.assertEqual((images(first_view), sum(map(images, third))), (0, 2))
        self.assertIn(IMAGE_DROPPED_NOTED, text_of(first_view))
        self.assertIn(READING, notes.read_text("utf-8"))
        # Asked for again, it comes back as a picture, with what the model wrote when it first saw it.
        again = next(m for m in fourth if m.get("tool_call_id") == "v4")
        self.assertEqual(images(again), 1)
        for expected in ("Đúng ảnh này đã xem ở bước 1 (hiện là bước 3)", READING, "Lượt xem thứ 4 của file này"):
            self.assertIn(expected, text_of(again))
        self.assertEqual(sum(map(images, fourth)), 2)
        # The reasoning stays in the history as the text of each reply (the digest).
        self.assertEqual([m["content"] for m in fourth if m["role"] == "assistant"],
                         ["Xem hoá đơn trước.", READING, "Ảnh đầu đã bị lược, xem lại."])
        self.assertNotIn("tool_error", trajectory.kinds())


if __name__ == "__main__":
    unittest.main()

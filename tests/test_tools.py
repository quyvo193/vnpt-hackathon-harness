import asyncio
import base64
import json
import math
import os
import random
import re
import shutil
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from vharness.contracts import Settings, ToolCall
from vharness.tools import CALL_SHAPES, TOOL_SPECS, Toolbox

# Stand-ins for container programs the development host may lack. The image programs log their arguments.
SHIMS = {
    "timeout": '#!/bin/bash\n[ "$1" = -k ] && shift 2\nlimit=$1; shift\n'
               '[ -n "$FAKE_TIMEOUT" ] && { "$@"; sleep "$limit"; exit 124; }\n'
               # like the real one: the command gets its own process group
               "exec perl -e 'setpgrp; exec @ARGV' -- \"$@\"\n",
    "realpath": '#!/bin/bash\nwhile [[ "$1" == -* ]]; do shift; done\ncase "$1" in /*) echo "$1";; *) echo "$PWD/$1";; esac\n',
    "base64": '#!/usr/bin/env python3\nimport base64,sys\nf=[a for a in sys.argv[1:] if not a.startswith("-")]\n'
              'd=open(f[0],"rb").read() if f else sys.stdin.buffer.read()\n'
              'sys.stdout.buffer.write(base64.b64decode(d) if "-d" in sys.argv else base64.b64encode(d))\n',
    # source size comes from FAKE_SIZE; a generated file holds its own "w h" on its first line
    "identify": '#!/bin/bash\nf="${@: -1}"; f="${f%%\\[*}"\n'
                'if [[ "$f" == */out.* ]]; then head -n 1 "$f"; exit; fi\n'
                'grep -q NOTIMG "$f" && { echo "identify: no decode delegate" >&2; exit 1; }\necho "$FAKE_SIZE ${FAKE_FMT:-PNG} $FAKE_ORIENT"\n',
    "convert": '#!/bin/bash\necho "$*" >> "$FAKE_LOG"\necho "convert: noisy warning" >&2\no="${@: -1}"; o="${o#*:}"\ns=$FAKE_SIZE\n'
               'while [ $# -gt 0 ]; do [ "$1" = -resize ] && s="${2%!}"; [ "$1" = -crop ] && s="${2%%+*}"; shift; done\n'
               'echo "${s/x/ }" > "$o"\n[[ "$o" == *.png ]] && head -c "${FAKE_BYTES:-0}" /dev/zero >> "$o"\n'
               '[[ "$o" == *.jpg ]] && head -c "${FAKE_JPG_BYTES:-0}" /dev/zero >> "$o"\ntrue\n',
    "pdftoppm": '#!/bin/bash\necho "pdftoppm $*" >> "$FAKE_LOG"\necho page > "${@: -1}.png"\n',
}


class LocalEnv:
    """Runs exec() in host bash and merges stderr into stdout, as Harbor's docker environment does."""

    def __init__(self, root: Path):
        self.root = root
        self.calls, self.uploads = [], []
        self.upload_error = None
        bin_dir = root / "bin"
        bin_dir.mkdir()
        for name, body in SHIMS.items():
            (bin_dir / name).write_text(body)
            (bin_dir / name).chmod(0o755)
        self.log = root / "log"
        self.log.write_text("")
        self.env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FAKE_LOG": str(self.log),
                    "FAKE_SIZE": "3000 2000"}

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append((command, timeout_sec))
        p = subprocess.run(["bash", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, env=self.env, cwd=self.root)
        self.received = len(p.stdout)
        return SimpleNamespace(stdout=p.stdout.decode(errors="replace") or None, stderr=None, return_code=p.returncode)

    async def upload_file(self, source_path, target_path):
        self.uploads.append((Path(source_path), target_path, stat.S_IMODE(os.stat(source_path).st_mode)))
        if self.upload_error:
            raise self.upload_error
        shutil.copyfile(source_path, target_path)


class ScriptedEnv:
    def __init__(self, stdout=None, stderr=None, code=0, error=None, delay=0.0):
        self.result = SimpleNamespace(stdout=stdout, stderr=stderr, return_code=code)
        self.error, self.delay, self.calls = error, delay, []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append((command, timeout_sec))
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return self.result

    async def upload_file(self, source_path, target_path):
        raise RuntimeError("cp failed")


class Base(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.scratch = self.root / "logs" / "scratch"
        self.env = LocalEnv(self.root)

    async def call(self, name, args, env=None, time_left=500.0, raw="", **settings):
        box = Toolbox(env or self.env, Settings(**settings), scratch_dir=self.scratch)
        return await box.execute(ToolCall("id", name, args, raw), time_left=time_left)


class ShellTest(Base):
    async def test_success_and_exit_code(self):
        r = await self.call("run_shell", {"command": "echo 'xin chào'; echo err >&2; exit 3"})
        self.assertEqual(r.text, "exit=3\nxin chào\nerr")
        self.assertEqual((await self.call("run_shell", {"command": "true"})).text, "exit=0")

    async def test_background_child_holding_stdout_does_not_block_and_survives(self):
        started = time.monotonic()
        r = await self.call("run_shell", {"command": f"(sleep 3; echo alive > {self.root}/late) & echo started"})
        self.assertLess(time.monotonic() - started, 2.5)
        self.assertEqual(r.text, "exit=0\nstarted")
        await asyncio.sleep(3.5 - (time.monotonic() - started))
        self.assertTrue((self.root / "late").exists())

    async def test_stdin_is_empty(self):
        self.assertEqual((await self.call("run_shell", {"command": "cat; echo end"})).text, "exit=0\nend")

    async def test_huge_output_is_cut_in_container(self):
        r = await self.call("run_shell", {"command": "echo BEGIN; head -c 30000000 /dev/zero | tr '\\0' x; echo END; exit 7"})
        self.assertTrue(r.text.startswith("exit=7\nBEGIN\nxx"))
        self.assertTrue(r.text.endswith("xxEND"))
        self.assertLess(len(r.text), 8200)
        self.assertLess(self.env.received, 4 * 8000 + 500)
        self.assertIn("30000010 byte", r.text)          # the real total, not a wrong "cut" figure
        self.assertNotIn("đã cắt", r.text)

    async def test_command_text_is_on_no_process_command_line(self):
        # So `pkill -f <text>` hits its target only, not the wrapper that carries the command.
        number = f"{random.randint(10**8, 10**9)}"
        r = await self.call("run_shell", {"command": f"sleep {number} & sleep 0.3; pkill -f 'sleep {number}'; "
                                                     f"echo \"còn chạy\"; ps -A -o args= | grep -c '[{number[0]}]{number[1:]}'"})
        self.assertRegex(r.text, r"còn chạy\n0\b")
        self.assertNotIn(number, self.env.calls[-1][0])

    async def test_command_text_reaches_bash_unchanged(self):
        for command, expected in (("- 2>/dev/null; echo $?", "127"), ("echo \"$0\" 'a\"b' `echo c`", "bash a\"b c"),
                                  ("cat <<'EOF'\nđ $x\nEOF", "đ $x"), ("# ghi chú\necho 1 # x", "1"),
                                  ("f() { return 9; }; f; echo $?", "9"), ("echo \\\\ '%s'", "\\ %s")):
            r = await self.call("run_shell", {"command": command})
            self.assertEqual(r.text, f"exit=0\n{expected}")

    async def test_error_text_has_no_random_path(self):
        first, second = [(await self.call("run_shell", {"command": "khong_co_lenh"})).text for _ in range(2)]
        self.assertEqual(first, second)
        self.assertNotIn("vh-", first)

    async def test_signal_exit_without_output_is_explained(self):
        for command, code in (("kill $$", 143), ("kill -9 $$", 137)):
            r = await self.call("run_shell", {"command": command})
            self.assertRegex(r.text, rf"\Aexit={code}\n.*tín hiệu")
        r = await self.call("run_shell", {"command": "x"}, ScriptedEnv(code=143))
        self.assertIn("tín hiệu", r.text)
        for command in ("echo a; kill $$", "exit 1"):
            self.assertNotIn("tín hiệu", (await self.call("run_shell", {"command": command})).text)

    async def test_multibyte_output_over_the_byte_cap(self):
        r = await self.call("run_shell", {"command": "for i in $(seq 3000); do printf '😀đỏ'; done"}, tool_output_chars=1000)
        body = r.text.split("\n", 1)[1]
        self.assertNotIn("\ufffd", body)
        self.assertGreater(len(body), 1000)

    async def test_temp_file_removed(self):
        await self.call("run_shell", {"command": "echo hi"})
        name = re.search(r"/tmp/\.vh-\w+", self.env.calls[0][0])[0]
        self.assertEqual(list(Path("/tmp").glob(Path(name).name + "*")), [])

    async def test_runaway_output_is_stopped(self):
        # `other` belongs to an earlier call and has to survive.
        await self.call("run_shell", {"command": f"(sleep 4; echo alive > {self.root}/other) &"})
        started = time.monotonic()
        with patch("vharness.tools.MAX_CAPTURE_BYTES", 1_000_000):
            r = await self.call("run_shell", {"command": f"echo $$ > {self.root}/pid; echo BEGIN; yes abc; echo NEVER"})
        self.assertLess(time.monotonic() - started, 3)
        self.assertRegex(r.text, r"\Aexit=137\n.*vượt 1 MB.*đã bị dừng.*\nBEGIN\nabc\n")
        self.assertTrue(r.text.rstrip().endswith("abc"))
        self.assertNotRegex(r.text, r"\d{6}")          # sizes differ from run to run
        self.assertLess(len(r.text), 8400)
        pid = (self.root / "pid").read_text().strip()
        ps = subprocess.run(["ps", "-A", "-o", "pgid="], capture_output=True, text=True).stdout.split()
        self.assertNotIn(pid, ps)
        name = re.search(r"/tmp/\.(vh-\w+)", self.env.calls[-1][0])[1]
        self.assertEqual(list(Path("/tmp").glob(f".{name}*")), [])
        await asyncio.sleep(4.5 - (time.monotonic() - started))
        self.assertTrue((self.root / "other").exists())

    async def test_surviving_writer_does_not_stall_the_result(self):
        # A detached child keeps appending while the result is read; plain `tail -c N file` would chase it for ever.
        writer = "perl -e 'setpgrp; $|=1; $s=q(z)x65536; for(1..12000){print $s}' &"     # < 0.8 GB, a second or so
        started = time.monotonic()
        with patch("vharness.tools.MAX_CAPTURE_BYTES", 10**12):
            r = await self.call("run_shell", {"command": f"{writer} sleep 0.1; exit 5"})
        self.assertTrue(r.text.startswith("exit=5\nzz"))
        self.assertLess(self.env.received, 4 * 8000 + 500)
        self.assertLess(time.monotonic() - started, 1)
        self.assertNotIn("tail -c 1", self.env.calls[-1][0])

    async def test_watchdog_ends_with_the_command_and_adds_no_delay(self):
        started = time.monotonic()
        r = await self.call("run_shell", {"command": "true"})
        self.assertLess(time.monotonic() - started, 0.8)
        self.assertEqual(r.text, "exit=0")
        await asyncio.sleep(0.4)
        name = re.search(r"/tmp/\.(vh-\w+)", self.env.calls[-1][0])[1]
        self.assertNotIn(name, subprocess.run(["ps", "-A", "-o", "args="], capture_output=True, text=True).stdout)

    async def test_command_can_receive_sigint(self):
        code = "import signal; print(signal.getsignal(signal.SIGINT) == signal.default_int_handler)"
        self.assertIn("True", (await self.call("run_shell", {"command": f"python3 -c '{code}'"})).text)

    async def test_raw_output_sliced_before_sanitising(self):
        env = ScriptedEnv("dữ liệu \x1b[31mđỏ\x1b[0m\r\n" * 3_000_000)
        started = time.monotonic()
        r = await self.call("run_shell", {"command": "x"}, env)
        self.assertLess(time.monotonic() - started, 1)
        self.assertLess(len(r.text), 8200)

    async def test_none_output(self):
        r = await self.call("run_shell", {"command": "true"}, ScriptedEnv())
        self.assertTrue(r.text.startswith("exit=0"))

    async def test_separate_stderr(self):
        r = await self.call("run_shell", {"command": "x"}, ScriptedEnv("out", "bad", 1))
        self.assertTrue(r.text.endswith("out\n[stderr]\nbad"))

    async def test_truncation_keeps_head_and_tail(self):
        r = await self.call("run_shell", {"command": "x"}, ScriptedEnv("H" * 5000 + "T" * 5000), tool_output_chars=1000)
        self.assertEqual((r.text.count("H"), r.text.count("T")), (600, 400))
        self.assertIn("9000", r.text)

    async def test_sanitise(self):
        r = await self.call("run_shell", {"command": "x"}, ScriptedEnv("a\x00b\x1b[31mđỏ\x1b[0m\tc\r\nd\ud800\x07"))
        self.assertTrue(r.text.endswith("a\ufffdbđỏ\tc\nd\ufffd\ufffd"))
        r.text.encode("utf-8")

    async def test_timeout_caps(self):
        for args, left, limit in (({}, 500, 60), ({"timeout_sec": 9999}, 500, 180), ({"timeout_sec": 100}, 30, 25),
                                  ({"timeout_sec": "20"}, 500, 20), ({"timeout_sec": 0}, 500, 1), ({}, 3.5, 1)):
            env = ScriptedEnv()
            await self.call("run_shell", {"command": "x", **args}, env, time_left=left)
            command, outer = env.calls[0]
            self.assertIn(f"timeout -k 2 {limit} ", command)
            self.assertLessEqual(outer, math.ceil(left))
            self.assertGreater(outer, limit)

    async def test_no_time_left(self):
        for name, args in (("run_shell", {"command": "x"}), ("view_image", {"path": "/a"}),
                           ("write_file", {"path": "/a", "content": ""})):
            for left in (-5, 2.5):
                env = ScriptedEnv()
                r = await self.call(name, args, env, time_left=left)
                self.assertEqual(env.calls, [])
                self.assertIn("hết thời gian", r.text)
        self.assertTrue((await self.call("finish", {"summary": "x"}, time_left=0)).is_finish)

    async def test_last_reply_before_deadline_still_gets_time(self):
        settings = Settings()
        for arrive, limit in ((500, 60), (532, 48), (539.5, 40)):
            env = ScriptedEnv("ok")
            await self.call("run_shell", {"command": "x"}, env, time_left=settings.tool_deadline_sec - arrive)
            self.assertIn(f"timeout -k 2 {limit} bash -c", env.calls[0][0])

    async def test_harbor_timeout(self):
        for error in (RuntimeError("Command timed out after 65 seconds"), asyncio.TimeoutError()):
            r = await self.call("run_shell", {"command": "x"}, ScriptedEnv(error=error))
            self.assertIn("60", r.text)
            self.assertIn("nohup", r.text)

    async def test_inner_timeout_keeps_partial_output(self):
        self.env.env["FAKE_TIMEOUT"] = "1"
        r = await self.call("run_shell", {"command": "echo partial", "timeout_sec": 1})
        self.assertIn("1s", r.text)
        self.assertIn("nohup", r.text)
        self.assertIn("partial", r.text)
        r = await self.call("run_shell", {"command": "x"}, ScriptedEnv("own code", code=124))
        self.assertTrue(r.text.startswith("exit=124"))

    async def test_other_error_and_cancel(self):
        r = await self.call("run_shell", {"command": "x"}, ScriptedEnv(error=RuntimeError("daemon gone")))
        self.assertIn("daemon gone", r.text)
        with self.assertRaises(asyncio.CancelledError):
            await self.call("run_shell", {"command": "x"}, ScriptedEnv(error=asyncio.CancelledError()))


class ImageTest(Base):
    def image(self, name="ảnh $(x) 'a' [1]:%d.png", data="IMG"):
        p = self.root / name
        p.write_text(data)
        return str(p)

    async def test_downscale_and_mapping(self):
        path = self.image()
        r = await self.call("view_image", {"path": path})
        self.assertEqual(len(r.images), 1, r.text)
        head, data = r.images[0].split(",", 1)
        self.assertEqual(head, "data:image/png;base64")
        self.assertEqual(base64.b64decode(data).decode().split(), ["1280", "853"])
        for s in (path, "3000x2000", "1280x853", "x_gốc = x_ảnh × 2.34375"):
            self.assertIn(s, r.text)

    async def test_small_image_untouched(self):
        self.env.env["FAKE_SIZE"] = "800 600"
        r = await self.call("view_image", {"path": self.image()})
        self.assertNotIn("-resize", self.env.log.read_text())
        self.assertIn("trùng", r.text)

    async def test_crop_zoom_mapping(self):
        r = await self.call("view_image", {"path": self.image(), "crop": [100, 50, 400, 300], "zoom": 2})
        self.assertIn("-crop 400x300+100+50 +repage", self.env.log.read_text())
        self.assertIn("800x600", r.text)
        self.assertIn("x_gốc = 100 + x_ảnh × 0.5", r.text)
        self.assertIn("y_gốc = 50 + y_ảnh × 0.5", r.text)

    async def test_caps_and_clamping(self):
        r = await self.call("view_image", {"path": self.image(), "max_side": 9999, "zoom": 4})
        self.assertIn("2000x1333", r.text)
        r = await self.call("view_image", {"path": self.image(), "crop": [2900, 1900, 500, 500]})
        self.assertIn("w=100 h=100", r.text)
        r = await self.call("view_image", {"path": self.image(), "crop": [5000, 0, 10, 10]})
        self.assertEqual(r.images, [])
        self.assertIn("3000x2000", r.text)

    async def test_exif_orientation(self):
        self.env.env["FAKE_ORIENT"] = "RightTop"
        r = await self.call("view_image", {"path": self.image()})
        self.assertIn("-auto-orient", self.env.log.read_text())
        self.assertIn("2000x3000", r.text)
        self.assertIn("853x1280", r.text)
        self.assertIn("đã xoay", r.text)
        r = await self.call("view_image", {"path": self.image(), "crop": [0, 2500, 100, 400]})
        self.assertIn("y=2500 w=100 h=400", r.text)
        self.env.env["FAKE_ORIENT"] = "TopLeft"
        self.assertNotIn("đã xoay", (await self.call("view_image", {"path": self.image()})).text)

    async def test_image_limit_per_reply(self):
        self.env.env["FAKE_SIZE"] = "10 10"
        box = Toolbox(self.env, Settings(max_images_in_context=2), scratch_dir=self.scratch)

        async def view(path):
            return await box.execute(ToolCall("i", "view_image", {"path": path}), time_left=500)

        good = self.image()
        for _ in range(3):     # not enforced until the loop announces replies
            self.assertTrue((await view(good)).images)
        for _ in range(2):
            box.begin_reply()
            self.assertFalse((await view("/missing.png")).images)     # failures do not count
            self.assertTrue((await view(good)).images)
            self.assertTrue((await view(good)).images)
            before = len(self.env.calls)
            r = await view(good)
            self.assertEqual((r.images, len(self.env.calls)), ([], before))
            self.assertIn("CHƯA xem", r.text)
            self.assertIn("2 ảnh", r.text)

    async def test_pdf_page(self):
        path = self.image("a.pdf", "%PDF-1.4")
        r = await self.call("view_image", {"path": path + "[2]"})
        self.assertEqual(len(r.images), 1, r.text)
        self.assertIn("-f 3 -l 3", self.env.log.read_text())
        self.assertIn("trang 3", r.text)
        self.assertNotIn("-auto-orient", self.env.log.read_text())

    async def test_errors(self):
        self.assertIn("Không tìm thấy", (await self.call("view_image", {"path": "/nope.png"})).text)
        self.assertIn("thư mục", (await self.call("view_image", {"path": str(self.root)})).text)
        r = await self.call("view_image", {"path": self.image("b.png", "NOTIMG")})
        self.assertIn("no decode delegate", r.text)
        self.env.env["FAKE_FMT"] = "TXT"
        r = await self.call("view_image", {"path": self.image("b.txt")})
        self.assertEqual(r.images, [])

    async def test_oversize_uses_jpeg_then_gives_up(self):
        self.env.env["FAKE_BYTES"] = "3100000"
        r = await self.call("view_image", {"path": self.image()})
        self.assertTrue(r.images[0].startswith("data:image/jpeg;base64,"))
        self.env.env["FAKE_JPG_BYTES"] = "3100000"
        r = await self.call("view_image", {"path": self.image()})
        self.assertEqual(r.images, [])
        self.assertIn("max_side", r.text)

    async def test_exec_failure(self):
        r = await self.call("view_image", {"path": "/a"}, ScriptedEnv(error=RuntimeError("Command timed out after 9 seconds")))
        self.assertEqual(r.images, [])
        self.assertTrue(r.text)


class FakeReader:
    """Stands in for reader.Reader: answers with `answer` (raises it when it is an exception) after `delay`."""

    def __init__(self, answer="Số HĐ: 0012[?]4", delay=0.0):
        self.answer, self.delay = answer, delay
        self.calls, self.active, self.peak = [], 0, 0

    async def read(self, data_url, *, label, time_left):
        self.calls.append((data_url, label, time_left))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.active -= 1
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


class ImageMemoryTest(Base):
    NOTE = "Hoá đơn số 00124, tổng 1.250.000 đ, người ký Đỗ Văn A."

    def setUp(self):
        super().setUp()
        self.notes = self.root / "ghi chú" / "notes.md"
        self.notes.parent.mkdir()
        patcher = patch("vharness.tools.IMAGE_NOTES_FILE", str(self.notes))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.box = self.make()

    def make(self, reader=None, **settings):
        return Toolbox(self.env, Settings(**settings), scratch_dir=self.scratch, reader=reader)

    def image(self, name="a.png", data="IMG"):
        (self.root / name).write_text(data)
        return str(self.root / name)

    async def view(self, path, box=None, **args):
        return await (box or self.box).execute(ToolCall("v", "view_image", {"path": path, **args}), time_left=500)

    async def said(self, step, text, box=None):
        await (box or self.box).observe_reply(step=step, text=text, time_left=500)

    async def test_a_repeat_gets_the_image_again_with_the_note_taken_of_it(self):
        path = self.image()
        await self.said(4, None)
        first = await self.view(path)
        self.assertEqual(len(first.images), 1)
        self.assertIn("Lượt xem thứ 1 của file này", first.text)
        self.assertNotIn("đã xem", first.text)
        await self.said(5, self.NOTE)
        await self.said(6, "chuyện khác")              # only the reply right after the picture is its note
        for number in (2, 3, 4, 5):                    # nothing ever keeps the model from the picture
            again = await self.view(path)
            self.assertEqual(again.images, first.images)
            for expected in (path, "Đúng ảnh này đã xem ở bước 4 (hiện là bước 6)", self.NOTE,
                             f"Lượt xem thứ {number} của file này"):
                self.assertIn(expected, again.text)
            self.assertNotIn("chuyện khác", again.text)
            self.assertNotIn("không gửi", again.text)
            self.assertNotIn("chưa gửi", again.text)

    async def test_the_note_next_to_a_repeated_image_is_cut_short(self):
        path = self.image()
        await self.view(path)
        await self.said(1, "n" * 1400)
        again = await self.view(path)
        self.assertEqual(len(again.images), 1)
        self.assertEqual(again.text.count("n" * 600), 1)
        self.assertNotIn("n" * 601, again.text)
        self.assertIn("đã lược 800 ký tự", again.text)

    async def test_the_reply_after_a_second_look_replaces_the_note(self):
        path = self.image()
        for step, text in ((1, "đọc lần đầu"), (2, None), (3, "đọc lại: số 00124")):
            await self.view(path)
            await self.view(path)
            await self.said(step, text)
        self.assertIn("đọc lại: số 00124", (await self.view(path)).text)

    async def test_without_a_note_the_image_is_always_sent(self):
        path = self.image()
        for _ in range(4):
            self.assertEqual(len((await self.view(path)).images), 1)
        await self.said(2, "  ")                      # an empty reply is asked again: the note is the next one
        self.assertEqual(len((await self.view(path)).images), 1)
        await self.said(3, self.NOTE)
        noted = await self.view(path)
        self.assertEqual(len(noted.images), 1)
        self.assertIn(self.NOTE, noted.text)

    async def test_the_key_is_the_content_not_the_path(self):
        path = self.image()
        await self.view(path)
        await self.said(1, self.NOTE)
        self.env.env["FAKE_BYTES"] = "7"              # the same path now gives other bytes
        changed = await self.view(path)
        self.assertEqual(len(changed.images), 1)
        self.assertNotIn("đã xem", changed.text.lower().replace("lượt xem", ""))
        del self.env.env["FAKE_BYTES"]
        copy = await self.view(self.image("bản sao.png"))     # other path, the bytes of the first
        self.assertEqual(len(copy.images), 1)
        self.assertIn(self.NOTE, copy.text)
        self.assertIn(f"khi đó là {path}", copy.text)
        self.assertIn("Lượt xem thứ 1", copy.text)            # the counter goes by file

    async def test_other_arguments_are_another_image(self):
        path = self.image()
        await self.view(path)
        await self.said(1, self.NOTE)
        crop = await self.view(path, crop=[0, 0, 400, 300], zoom=2)
        self.assertEqual(len(crop.images), 1)
        self.assertIn("Lượt xem thứ 2 của file này", crop.text)
        await self.said(2, "vùng trên: MST 0101234567")
        again = await self.view(path, crop=[0, 0, 400, 300], zoom=2)
        self.assertEqual(len(again.images), 1)
        self.assertIn("MST 0101234567", again.text)
        self.assertIn("Lượt xem thứ 3", again.text)
        other = await self.view(self.image("b.png"), max_side=500)
        self.assertIn("Lượt xem thứ 1", other.text)

    async def test_pages_of_a_pdf_are_counted_apart(self):
        path = self.image("a.pdf", "%PDF-1.4")
        self.env.env["FAKE_SIZE"] = "800 600"
        for page, count in ((0, 1), (1, 1), (1, 2)):
            self.assertIn(f"Lượt xem thứ {count} của trang này", (await self.view(f"{path}[{page}]", max_side=500 + page)).text)

    async def test_every_image_of_a_reply_gets_the_text_of_the_next_one(self):
        first, second = self.image(), self.image("b.png")
        await self.view(first)
        await self.view(second, crop=[0, 0, 50, 50])
        await self.said(2, "x" * 5000)
        for result in (await self.view(first), await self.view(second, crop=[0, 0, 50, 50])):
            self.assertEqual(len(result.images), 1)
            self.assertIn("x" * 600, result.text)
        saved = self.notes.read_text("utf-8")              # Settings.image_note_chars: 60% head, 40% tail
        self.assertIn("x" * 900 + "\n...[đã cắt 3500 ký tự ở giữa]...\n" + "x" * 600 + "\n", saved)
        self.assertNotIn("x" * 901, saved)
        box = self.make(image_note_chars=40)
        await self.view(first, box)
        await self.said(1, "đ" * 500, box)
        self.assertLess((await self.view(first, box)).text.count("đ"), 60)

    async def test_an_answer_without_the_picture_does_not_use_up_the_image_limit(self):
        box = self.make(max_images_in_context=1, reader=FakeReader())
        seen, new = self.image(), self.image("b.png")
        await self.view(seen, box)
        box.begin_reply()
        self.assertEqual((await self.view(seen, box)).images, [])       # the transcript, once
        self.assertEqual(len((await self.view(new, box, max_side=640)).images), 1)
        self.assertIn("CHƯA xem", (await self.view(seen, box)).text)

    async def test_notes_are_appended_to_a_file_in_the_container(self):
        first, second = self.image(), self.image("b.png")
        await self.view(first)
        await self.view(second, crop=[10, 20, 50, 60])
        self.assertFalse(self.notes.exists())
        await self.said(7, self.NOTE)
        await self.view(second, max_side=320)
        await self.said(8, "dòng 2: 'nháy' \"kép\" $HOME")
        text = self.notes.read_text("utf-8")
        self.assertEqual(text.count(self.NOTE), 1)            # one block for the images of one reply
        for expected in (f"- {first}\n", f"- {second} [crop x=10 y=20 w=50 h=60]\n", "bước 7", "bước 8",
                         "dòng 2: 'nháy' \"kép\" $HOME"):
            self.assertIn(expected, text)

    async def test_a_notes_file_that_cannot_be_written_fails_nothing(self):
        path = self.image()
        broken = []
        run = self.env.exec

        async def exec_(command, **kwargs):
            if "base64 -d >>" in command:
                broken.append(command)
                raise RuntimeError("container gone")
            return await run(command, **kwargs)

        for target, env_exec in ((str(self.root), run), (str(self.notes), exec_)):   # a directory; a failing exec
            with self.subTest(target=target), patch("vharness.tools.IMAGE_NOTES_FILE", target):
                self.env.exec = env_exec
                box = self.make(reader=FakeReader())
                self.assertEqual(len((await self.view(path, box)).images), 1)
                await self.said(1, self.NOTE, box)
                again = await self.view(path, box)
                self.assertEqual(again.images, [])
                self.assertIn(self.NOTE, again.text)
        self.assertEqual(len(broken), 2)                       # the transcript and the note
        self.assertFalse(self.notes.exists())

    async def test_memory_can_be_switched_off(self):
        box = self.make(image_memory=False, reader=FakeReader())
        path = self.image()
        for step in (1, 2, 3):
            result = await self.view(path, box)
            await self.said(step, self.NOTE, box)
            self.assertEqual(len(result.images), 1)
            self.assertNotIn("Lượt xem", result.text)
            self.assertNotIn("Bản chép", result.text)
        self.assertFalse(self.notes.exists())

    async def test_failures_are_not_remembered(self):
        result = await self.view(str(self.root / "missing.png"))
        self.assertIn("Không tìm thấy", result.text)
        self.assertNotIn("Lượt xem", result.text)
        self.assertIn("Lượt xem thứ 1", (await self.view(self.image("missing.png"))).text)

    # -- the reader

    async def test_a_new_image_is_transcribed_once(self):
        reader = FakeReader()
        box = self.make(reader=reader)
        path = self.image()
        first = await self.view(path, box, crop=[0, 0, 400, 300])
        self.assertEqual(len(first.images), 1)
        self.assertIn("Bản chép tự động (có thể sai; ký tự không chắc đánh dấu [?]):\nSố HĐ: 0012[?]4", first.text)
        ((url, label, time_left),) = reader.calls
        self.assertEqual((url, label), (first.images[0], f"{path} [crop x=0 y=0 w=400 h=300]"))
        self.assertTrue(400 < time_left <= 500)
        self.assertIn("Số HĐ: 0012[?]4", self.notes.read_text("utf-8"))
        again = await self.view(path, box, crop=[0, 0, 400, 300])      # no note yet: the transcript answers
        self.assertEqual(again.images, [])
        self.assertIn("Số HĐ: 0012[?]4", again.text)
        self.assertIn("chưa gửi ảnh", again.text)
        await self.said(2, self.NOTE, box)
        for name in ("a.png", "copy.png", "a.png"):                    # from the third request on: the image, always
            later = await self.view(self.image(name), box, crop=[0, 0, 400, 300])
            self.assertEqual(later.images, first.images)
            self.assertIn(self.NOTE, later.text)
            self.assertIn("Đúng ảnh này đã xem", later.text)
        self.assertEqual(len(reader.calls), 1)

    async def test_a_long_transcript_is_cut_in_the_result_and_whole_in_the_file(self):
        box = self.make(reader=FakeReader("d" * 2990 + "CUỐI" + "t" * 4000))
        path = self.image()
        for result in (await self.view(path, box), await self.view(path, box)):
            self.assertIn("\n" + "d" * 2990 + "CUỐI" + "t" * 6 + "\n[…", result.text)
            self.assertNotIn("t" * 7, result.text)
            self.assertIn(f"bản chép bị cắt, còn 3994 ký tự; bản đầy đủ ở `{self.notes}`", result.text)
        self.assertIn("CUỐI" + "t" * 4000 + "\n", self.notes.read_text("utf-8"))
        with patch("vharness.tools.IMAGE_NOTES_FILE", str(self.root)):      # not writable: no pointer to it
            box = self.make(reader=FakeReader("d" * 5000))
            result = await self.view(path, box)
        self.assertIn("bản chép bị cắt, còn 2000 ký tự …]", result.text)
        self.assertFalse(box.image_notes_written)

    async def test_close_ends_a_transcription_still_in_flight(self):
        reader = FakeReader(delay=3600)
        box = self.make(reader=reader)
        calls = [ToolCall("a", "view_image", {"path": self.image()}),
                 ToolCall("b", "view_image", {"path": self.image("b.png"), "max_side": 640})]
        box.begin_reply(calls, 500)
        running = asyncio.ensure_future(box.execute(calls[0], time_left=500))
        while reader.active < 2:
            await asyncio.sleep(0.01)
        running.cancel()                              # the runner's kill at the task timeout
        with self.assertRaises(asyncio.CancelledError):
            await running
        self.assertEqual(reader.active, 2)            # shielded from the caller: still asking the gateway
        await box.close()
        self.assertEqual(reader.active, 0)
        self.assertEqual([task for task in asyncio.all_tasks() if task is not asyncio.current_task()], [])
        await box.close()                             # nothing left; never raises
        await self.make().close()

    async def test_an_image_the_model_never_got_is_forgotten(self):
        first, second = self.image(), self.image("b.png")
        await self.view(first)
        await self.view(second, max_side=640)
        self.box.forget_newest_image()                # the history took it out of a refused request
        await self.said(2, self.NOTE)
        self.assertIn(self.NOTE, (await self.view(first)).text)
        again = await self.view(second, max_side=640)
        self.assertNotIn("đã xem", again.text)
        self.assertNotIn(self.NOTE, again.text)
        self.box.forget_newest_image()
        self.box.forget_newest_image()
        self.box.forget_newest_image()                # nothing pending: nothing happens
        self.assertIn("Đúng ảnh này đã xem", (await self.view(first)).text)

    async def test_a_reader_that_fails_or_has_nothing_changes_nothing(self):
        for answer in (RuntimeError("gateway"), None, "", 5, asyncio.TimeoutError()):
            with self.subTest(answer=answer):
                reader = FakeReader(answer)
                box = self.make(reader=reader)
                path = self.image()
                for _ in range(2):          # no transcript, no note: the image again, and the reader is not asked again
                    result = await self.view(path, box)
                    self.assertEqual(len(result.images), 1)
                    self.assertNotIn("Bản chép", result.text)
                self.assertEqual(len(reader.calls), 1)

    async def test_a_reader_that_hangs_is_given_up(self):
        reader = FakeReader(delay=30)
        box = self.make(reader=reader, transcribe_timeout_sec=0.05)
        started = time.monotonic()
        with patch("vharness.tools.READER_GRACE_SEC", 0.05):
            result = await self.view(self.image(), box)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(len(result.images), 1)
        self.assertEqual(reader.active, 0)

    async def test_views_leading_a_reply_are_read_side_by_side(self):
        reader = FakeReader(delay=0.05)
        box = self.make(reader=reader)
        path, late = self.image(), str(self.root / "late.png")
        calls = [ToolCall("a", "view_image", {"path": path}),
                 ToolCall("b", "view_image", {"path": path, "crop": [0, 0, 100, 100]}),
                 ToolCall("c", "view_image", {"path": path}),                      # the bytes of "a"
                 ToolCall("d", "run_shell", {"command": f"cp {path} {late}"}),
                 ToolCall("e", "view_image", {"path": late, "max_side": 640})]     # exists only after "d"
        box.begin_reply(calls, 500)
        results = [await box.execute(call, time_left=500) for call in calls]
        self.assertEqual(reader.peak, 2)
        self.assertEqual([len(r.images) for r in results], [1, 1, 0, 0, 1])
        self.assertEqual([label for _, label, _ in reader.calls],
                         [path, f"{path} [crop x=0 y=0 w=100 h=100]", late])
        self.assertIn("1280x853", results[0].text)
        self.assertIn("w=100 h=100", results[1].text)
        self.assertIn("ĐÃ XEM", results[2].text)
        self.assertIn("Số HĐ", results[2].text)
        self.assertIn("640x427", results[4].text)

        sequential = FakeReader(delay=0.05)
        box = self.make(reader=sequential)
        box.begin_reply()                             # a loop that does not hand over the calls
        for call in calls[:2]:
            await box.execute(call, time_left=500)
        self.assertEqual((sequential.peak, len(sequential.calls)), (1, 2))

    async def test_starting_early_keeps_the_image_limit_and_the_errors(self):
        reader = FakeReader()
        box = self.make(reader=reader, max_images_in_context=2)
        path = self.image()
        calls = [ToolCall("a", "view_image", {"path": str(self.root / "missing.png")}),
                 ToolCall("b", "view_image", {"path": path}),
                 ToolCall("c", "view_image", {"path": path, "crop": [0, 0, 100, 100]}),
                 ToolCall("d", "view_image", {"path": path, "crop": [0, 0, 200, 200]})]
        box.begin_reply(calls, 500)
        results = [await box.execute(call, time_left=500) for call in calls]
        self.assertIn("Lỗi view_image: Không tìm thấy", results[0].text)
        self.assertEqual([len(r.images) for r in results], [0, 1, 1, 0])
        self.assertIn("CHƯA xem", results[3].text)
        self.assertEqual(len(reader.calls), 2)

        box.begin_reply(calls[1:2], 500)              # started and never executed: dropped with the next reply
        box.begin_reply([ToolCall("z", "view_image", None)], 500)
        self.assertIn("JSON", (await box.execute(ToolCall("z", "view_image", None), time_left=500)).text)
        await asyncio.sleep(0)

    async def test_without_a_reader_nothing_is_started_early(self):
        path = self.image()
        calls = [ToolCall("a", "view_image", {"path": path})]
        self.box.begin_reply(calls, 500)
        self.assertEqual(self.env.calls, [])
        await asyncio.sleep(0)
        self.assertEqual(self.env.calls, [])
        self.assertEqual(len((await self.box.execute(calls[0], time_left=500)).images), 1)


class WriteFileTest(Base):
    TEXT = "Tiếng Việt 'q' \"$HOME\" `x`\n" * 6000   # over two base64 chunks

    async def test_upload(self):
        p = self.root / "new dir" / "sub" / "đ'.json"
        r = await self.call("write_file", {"path": str(p), "content": self.TEXT})
        self.assertEqual(p.read_text("utf-8"), self.TEXT)
        self.assertIn(str(len(self.TEXT.encode())), r.text)
        self.assertIn(str(p), r.text)
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertEqual(self.env.uploads[0][2], 0o644)

    async def test_relative_path_resolved_before_upload(self):
        await self.call("write_file", {"path": "rel/a.txt", "content": "x"})
        self.assertEqual(self.env.uploads[0][1], str(self.root / "rel/a.txt"))

    async def test_json_content_is_serialised(self):
        p = self.root / "a.json"
        for value in ({"tên": "Đỗ", "n": [1]}, [], [{"a": 1.5}]):
            await self.call("write_file", {"path": str(p), "content": value})
            self.assertEqual(p.read_text("utf-8"), json.dumps(value, ensure_ascii=False, indent=2))

    async def test_fallback(self):
        self.env.upload_error = RuntimeError("cp failed")
        p = self.root / "a b.txt"
        for text in (self.TEXT, ""):
            r = await self.call("write_file", {"path": str(p), "content": text})
            self.assertEqual(p.read_text("utf-8"), text)
            self.assertIn("Đã ghi", r.text)
        self.assertEqual(list(self.scratch.iterdir()), [])
        self.assertLess(max(len(c) for c, _ in self.env.calls), 100_000)

    async def test_failures(self):
        r = await self.call("write_file", {"path": str(self.root), "content": "x"})
        self.assertIn("thư mục", r.text)
        self.assertEqual(self.env.uploads, [])
        r = await self.call("write_file", {"path": "/x/y", "content": "x"}, ScriptedEnv("denied", code=1))
        self.assertIn("denied", r.text)


class ProtocolTest(Base):
    async def test_specs(self):
        self.assertEqual([s["function"]["name"] for s in TOOL_SPECS], ["run_shell", "view_image", "write_file", "finish"])
        self.assertLess(len(str(TOOL_SPECS)), 3000)
        self.assertIn(f"{Settings().max_images_in_context} ảnh", TOOL_SPECS[1]["function"]["description"])

    async def test_finish(self):
        r = await self.call("finish", {"summary": "xong"})
        self.assertTrue(r.is_finish)
        self.assertEqual(r.finish_summary, "xong")
        for args, raw in (({}, ""), ({"summary": ""}, ""), ({"summary": None}, ""), (None, " ")):
            r = await self.call("finish", args, raw=raw)
            self.assertEqual((r.is_finish, r.finish_summary), (True, ""))
        self.assertFalse((await self.call("finish", None, raw='{"summary": "cụt')).is_finish)
        self.assertEqual(self.env.calls, [])

    async def test_bad_calls(self):
        for name, args in (("nope", {}), ("run_shell", None), ("run_shell", {}), ("run_shell", {"command": 5}),
                           ("run_shell", {"command": "x", "timeout_sec": "abc"}), ("run_shell", {"command": "x", "timeout_sec": True}),
                           ("run_shell", {"command": "x", "timeout_sec": float("inf")}), ("run_shell", {"command": "  "}),
                           ("view_image", {"path": "/a", "crop": [1, 2]}), ("view_image", {"path": "/a", "crop": [0, 0, 0, 5]}),
                           ("view_image", {"path": "/a", "zoom": "x"}), ("view_image", {"path": ""}),
                           ("write_file", {"path": "/a"}), ("write_file", {"path": "/a", "content": 12}),
                           ("run_shell", ["x"])):
            r = await self.call(name, args)
            self.assertTrue(r.text, name)
            self.assertFalse(r.is_finish)
            self.assertIn("run_shell" if name == "nope" else name, r.text)
        self.assertEqual(self.env.calls, [])

    async def test_output_listing(self):
        box = Toolbox(ScriptedEnv("time=... level=warning\n-rw-r--r-- 1 root root 5 Jan 1 a.json\n"), Settings(), scratch_dir=self.scratch)
        self.assertEqual(await box.output_dir_listing(), "-rw-r--r-- 1 root root 5 Jan 1 a.json")
        for env in (ScriptedEnv(), ScriptedEnv(error=RuntimeError("x"))):
            self.assertEqual(await Toolbox(env, Settings(), scratch_dir=self.scratch).output_dir_listing(), "")
        if not Path("/app/output").exists():
            self.assertEqual(await Toolbox(self.env, Settings(), scratch_dir=self.scratch).output_dir_listing(), "")



class RepeatedBadCallTest(Base):
    """`Settings.repeat_error_hint`: the same rejected call again gets a way out instead of the format again."""

    def box(self, **settings):
        return Toolbox(self.env, Settings(**settings), scratch_dir=self.scratch)

    async def run_calls(self, box, *calls):
        return [(await box.execute(ToolCall(f"c{i}", name, args, ""), time_left=500.0)).text
                for i, (name, args) in enumerate(calls)]

    async def test_write_file_without_content_is_sent_to_a_heredoc(self):
        target = self.root / "out" / "báo cáo.json"
        texts = await self.run_calls(self.box(), *[("write_file", {"path": str(target)})] * 6)
        first = texts[0]
        self.assertEqual(first, f"Lỗi gọi write_file: thiếu tham số bắt buộc `content`. Cách gọi đúng: {CALL_SHAPES['write_file']}")
        for text in texts[1:3]:     # 2nd and 3rd: the error, then the way out
            self.assertTrue(text.startswith(first + "\n"), text)
            self.assertIn("đã bị từ chối vì đúng lý do này", text)
            self.assertIn("run_shell", text)
            self.assertIn(f"`mkdir -p {target.parent} && cat > '{target}' <<'EOF'`", text)
            self.assertIn("nhiều lần gọi nhỏ", text)
        self.assertEqual(texts[1], texts[2])
        for count, text in zip((4, 5, 6), texts[3:]):      # from the 4th: only the short way out
            self.assertNotIn("Cách gọi đúng", text)
            self.assertNotIn(CALL_SHAPES["write_file"], text)
            self.assertTrue(text.startswith(f"Lần thứ {count} liên tiếp write_file bị từ chối"), text)
            self.assertIn(f"cat > '{target}' <<'EOF'", text)
            self.assertIn("KHÔNG gọi lại như cũ", text)
            self.assertLess(len(text), len(texts[1]))
            self.assertLess(len(text), 520)
        self.assertEqual(self.env.calls, [])
        self.assertFalse(target.exists())

    async def test_the_heredoc_it_describes_works(self):
        target = self.root / "chưa có" / "thư mục" / "out.txt"      # write_file would have made the directories
        box = self.box()
        texts = await self.run_calls(box, ("write_file", {"path": str(target)}), ("write_file", {"path": str(target)}))
        command = re.search(r"`(mkdir -p .*? <<'EOF')`", texts[1])[1]
        (text,) = await self.run_calls(box, ("run_shell", {"command": f"{command}\ngiá $HOME `x`\nEOF"}))
        self.assertEqual((text, target.read_text()), ("exit=0", "giá $HOME `x`\n"))

    async def test_parent_directory_in_the_hint(self):
        for path, start in (("/app/output/a.json", "`mkdir -p /app/output && cat > /app/output/a.json <<'EOF'`"),
                            ("/a.json", "`cat > /a.json <<'EOF'`"), ("a.json", "`cat > a.json <<'EOF'`"),
                            ("~/out/a b.json", "`mkdir -p \"$HOME\"/out && cat > \"$HOME\"/'out/a b.json' <<'EOF'`"),
                            ("out/kết quả/a.json", "`mkdir -p 'out/kết quả' && cat > 'out/kết quả/a.json' <<'EOF'`")):
            texts = await self.run_calls(self.box(), *[("write_file", {"path": path})] * 2)
            self.assertIn(start, texts[1], path)

    async def test_short_form_only_after_replies_in_which_to_react(self):
        missing = ToolCall("c", "write_file", {"path": "/tmp/a.txt"}, "")

        async def reply(box, calls):
            box.begin_reply(calls=[], time_left=500.0)
            return [(await box.execute(missing, time_left=500.0)).text for _ in range(calls)]

        # six such calls in one reply were all written before any answer: none of them gets the short form
        box = self.box()
        texts = await reply(box, 6)
        self.assertNotIn("đúng lý do này", texts[0])
        for text in texts[1:]:
            self.assertIn("Cách gọi đúng", text)
            self.assertIn("đúng lý do này", text)
        # the 2nd and 3rd reply still get the long form; the 4th reply the short one, with the calls counted
        for number in (2, 3):
            (text,) = await reply(box, 1)
            self.assertIn("Cách gọi đúng", text, number)
        texts = await reply(box, 2)
        for count, text in zip((9, 10), texts):
            self.assertTrue(text.startswith(f"Lần thứ {count} liên tiếp write_file bị từ chối"), text)
            self.assertNotIn("Cách gọi đúng", text)
        # one call per reply: the 4th call is the 4th reply
        box = self.box()
        texts = [(await reply(box, 1))[0] for _ in range(4)]
        self.assertEqual(["Cách gọi đúng" in text for text in texts], [True, True, True, False])

    async def test_other_bad_calls_get_the_plain_hint(self):
        cases = (("write_file", {"content": "x"}), ("write_file", {"path": "/a", "content": 12}), ("write_file", None),
                 ("run_shell", {}), ("view_image", {"path": "/a", "crop": [1, 2]}))
        for name, args in cases:
            with self.subTest(name=name, args=args):
                texts = await self.run_calls(self.box(), *[(name, args)] * 4)
                self.assertNotIn("đã bị từ chối", texts[0])
                self.assertIn("đã bị từ chối vì đúng lý do này", texts[1])
                self.assertIn("Hãy đổi cách làm", texts[1])
                self.assertTrue(texts[3].startswith(f"Lần thứ 4 liên tiếp {name} bị từ chối"), texts[3])
                for text in texts:
                    self.assertNotIn("heredoc", text)
                    self.assertNotIn("EOF", text)

    async def test_an_unusable_path_is_not_put_into_the_command(self):
        for path in ("/tmp/" + "a" * 300, "/tmp/a\nb", "/tmp/a\rb", "/tmp/dir\r/b"):
            texts = await self.run_calls(self.box(), *[("write_file", {"path": path})] * 2)
            self.assertIn("heredoc", texts[1])
            hint = texts[1].split("Hãy đổi cách làm")[1]
            self.assertNotIn(path, hint)
            self.assertNotIn("/tmp/", hint)
            self.assertIn("`mkdir -p /thư/mục && cat > /thư/mục/file <<'EOF'`", hint)

    async def test_success_or_another_error_starts_the_count_again(self):
        target = str(self.root / "a.txt")
        missing, written = ("write_file", {"path": target}), ("write_file", {"path": target, "content": "x"})
        box = self.box()
        texts = await self.run_calls(box, missing, missing, written, missing, missing)
        self.assertIn("đúng lý do này", texts[1])
        self.assertTrue(texts[2].startswith("Đã ghi 1 byte"), texts[2])
        self.assertEqual(texts[3], texts[0])            # after a success: the first of a new run
        self.assertEqual(texts[4], texts[1])
        # a different error of the same tool is not a repeat, and ends the run of the first one
        other = ("write_file", {"path": target, "content": 12})
        texts = await self.run_calls(self.box(), missing, other, missing, missing)
        self.assertNotIn("đúng lý do này", texts[1])
        self.assertNotIn("đúng lý do này", texts[2])
        self.assertIn("đúng lý do này", texts[3])
        # a tool that ran and failed is another outcome too
        texts = await self.run_calls(self.box(), ("run_shell", {}), ("run_shell", {"command": "exit 3"}), ("run_shell", {}))
        self.assertEqual((texts[1], texts[2]), ("exit=3", texts[0]))

    async def test_each_tool_counts_for_itself(self):
        missing = ("write_file", {"path": "/tmp/a.txt"})
        texts = await self.run_calls(self.box(), missing, ("run_shell", {"command": "true"}), ("run_shell", {}), missing)
        self.assertIn("đúng lý do này", texts[3])       # the previous call of *that tool* failed the same way
        self.assertNotIn("đúng lý do này", texts[2])

    async def test_off_switch(self):
        texts = await self.run_calls(self.box(repeat_error_hint=False), *[("write_file", {"path": "/tmp/a"})] * 5)
        self.assertEqual(len(set(texts)), 1)
        self.assertIn("Cách gọi đúng", texts[0])


if __name__ == "__main__":
    unittest.main()

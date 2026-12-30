import asyncio
import base64
import http.server
import json
import struct
import tempfile
import threading
import unittest
from pathlib import Path

from tests.test_tools import LocalEnv, ScriptedEnv
from vharness.contracts import Settings, ToolCall
from vharness.screen import BadAction, ScreenConfig, plan_actions, screen_mode
from vharness.tools import TOOL_SPECS, Toolbox, tool_specs

X_TEXT = 'Màn hình ảo đã chạy sẵn (`DISPLAY=:99`, 1280x800) ... (ví dụ `xdotool`) `import -window root /tmp/a.png`'
HTTP_TEXT = ("màn hình desktop ảo (`http://gui.local:8000`, token nằm ở `/app/.gui_token`)\n"
             "- `GET http://gui.local:8000/v1/screenshot`: nhận ảnh màn hình 1280x720 (PNG).\n"
             "- `POST http://gui.local:8000/v1/action`: gửi 1 thao tác")
X = ScreenConfig("x", display=":99", width=1280, height=800)
H = ScreenConfig("http", origin="http://g:1", token_path="/t", width=1280, height=720)


def png(w=1280, h=720, body=b"A"):
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", w, h) + body


def bodies(actions):
    return [s["post"] for s in plan_actions(actions, H).steps]


def argvs(actions):
    return [s["argv"] for s in plan_actions(actions, X).steps]


class ModeTest(unittest.TestCase):
    def test_modes(self):
        self.assertEqual(screen_mode(X_TEXT), X)
        self.assertEqual(screen_mode(HTTP_TEXT), ScreenConfig("http", origin="http://gui.local:8000",
                                                              token_path="/app/.gui_token", width=1280, height=720))
        self.assertEqual(screen_mode("dùng xdotool").display, ":99")
        self.assertEqual(screen_mode("export DISPLAY=:7").display, ":7")
        self.assertEqual(screen_mode("POST https://a.b/x/v1/action").origin, "https://a.b/x")
        self.assertEqual(screen_mode("https://a.b/v1/action, token ở /run/my-token.txt.").token_path, "/run/my-token.txt")
        for text in ("Đọc /app/files và ghi /app/output", "http://shop.local/v1/orders", ""):
            self.assertIsNone(screen_mode(text))


class PlanTest(unittest.TestCase):
    def test_http(self):
        self.assertEqual(bodies([
            {"type": "click", "x": "5", "y": 6.4}, {"type": "right_click", "x": 1, "y": 2},
            {"type": "double_click", "x": 1, "y": 2}, {"type": "drag", "x": 1, "y": 2, "to_x": 3, "to_y": 4},
            {"type": "type", "text": "Đỗ\u0302"}, {"type": "scroll", "x": 1, "y": 2, "dy": -23}, {"type": "scroll", "dy": 3}]), [
            {"type": "click", "x": 5, "y": 6}, {"type": "click", "x": 1, "y": 2, "button": "right"},
            {"type": "double_click", "x": 1, "y": 2}, {"type": "drag", "x": 1, "y": 2, "to_x": 3, "to_y": 4},
            {"type": "type", "text": "Đỗ\u0302"},
            *[{"type": "scroll", "x": 1, "y": 2, "dy": d} for d in (-10, -10, -3)],
            {"type": "scroll", "x": 640, "y": 360, "dy": 3}])

    def test_keys(self):
        for keys, expected in ((["ctrl", "Home"], [["ctrl", "home"]]), ("ctrl+Home", [["ctrl", "home"]]),
                               (["Control+Shift+T"], [["ctrl", "shift", "t"]]), ("Return", [["enter"]]),
                               (["Escape"], [["esc"]]), (["Page_Down"], [["pagedown"]]), ("ctrl++", [["ctrl", "+"]]),
                               ("+", [["+"]]), (["A"], [["shift", "a"]]), (["tab", "tab", "enter"], [["tab"], ["tab"], ["enter"]])):
            self.assertEqual([b["keys"] for b in bodies([{"type": "key", "keys": keys}])], expected, keys)
        self.assertEqual(argvs([{"type": "key", "keys": ["ctrl", "pageup"]}]), [["xdotool", "key", "ctrl+Prior"]])
        self.assertEqual(argvs([{"type": "key", "keys": "f5"}, {"type": "key", "keys": ["-"]}]),
                         [["xdotool", "key", "F5"], ["xdotool", "key", "minus"]])

    def test_wait_is_done_locally(self):
        for action, seconds in (({"seconds": 2}, 2), ({"seconds": 1500}, 1.5), ({"ms": 300}, 0.3), ({}, 1), ({"seconds": 90}, 30)):
            for config in (X, H):
                self.assertEqual(plan_actions([{"type": "wait", **action}], config).steps, [{"action": 0, "sleep": seconds}])

    def test_xdotool(self):
        got = argvs([{"type": "click", "x": 5, "y": 6}, {"type": "click", "x": 5, "y": 6, "button": "middle"},
                     {"type": "right_click", "x": 1, "y": 2}, {"type": "scroll", "x": 1, "y": 2, "dy": 4},
                     {"type": "scroll", "x": 1, "y": 2, "dy": -12}])
        self.assertEqual([a[-1] for a in got], ["1", "2", "3", "5", "4"])
        self.assertEqual(got[0], ["xdotool", "mousemove", "5", "6", "click", "1"])
        self.assertIn("12", got[4])
        drag = argvs([{"type": "drag", "x": 0, "y": 0, "to_x": 100, "to_y": 50}])[0]
        self.assertLess(drag.index("mousedown"), drag.index("100"))
        self.assertEqual(drag[-2:], ["mouseup", "1"])

    def test_invalid(self):
        for actions in ([{"type": "fly"}], [{"x": 1}], ["click"], [{"type": "click", "x": 1}], [{"type": "click", "x": 1, "y": "a"}],
                        [{"type": "type"}], [{"type": "type", "text": ""}], [{"type": "key", "keys": ["ctrl"]}],
                        [{"type": "key", "keys": ["ctrl", "a", "b"]}], [{"type": "key", "keys": ["foo"]}], [{"type": "key"}],
                        [{"type": "scroll", "dy": 0}], [{"type": "click", "x": 1, "y": 1, "button": "up"}],
                        [{"type": "wait", "seconds": -1}], [{"type": "wait"}] * 51):
            with self.assertRaises(BadAction, msg=str(actions)):
                plan_actions(actions, H)
        with self.assertRaisesRegex(BadAction, "1280x800"):
            plan_actions([{"type": "click", "x": 1280, "y": 5}], X)


class Service(http.server.BaseHTTPRequestHandler):
    def reply(self, code, data, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.server.auth.append(self.headers["Authorization"])
        self.reply(200, self.server.picture, "image/png")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.auth.append(self.headers["Authorization"])
        self.server.posts.append(body)
        if body.get("x") == 666:
            return self.reply(400, json.dumps({"error": {"code": "invalid_action", "message": "x ngoài màn hình"}}).encode())
        self.reply(200, b'{"ok": true, "step": 1}')

    def log_message(self, *args):
        pass


# `convert A B ... info:` compares (prints bbox and share); otherwise it writes its arguments to the output file.
CONVERT = '''#!/usr/bin/env python3
import sys
a = sys.argv[1:]
if a[-1] == "info:":
    same = open(a[0], "rb").read() == open(a[1], "rb").read()
    print("0 1280x720+0+0" if same else "0.03125 100x50+20+30")
else:
    open(a[-1].split(":", 1)[1], "w").write(" ".join(a[1:-1]))
'''


class ScreenToolTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.env = LocalEnv(self.root)
        (self.root / "bin/convert").write_text(CONVERT)
        (self.root / "token").write_text("SECRET\n")
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Service)
        self.server.picture, self.server.posts, self.server.auth = png(), [], []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.config = ScreenConfig("http", origin=f"http://127.0.0.1:{self.server.server_port}",
                                   token_path=str(self.root / "token"), width=1280, height=720,
                                   state_path=str(self.root / "prev.png"))
        self.box = self.toolbox(self.config)

    def toolbox(self, config, env=None, **settings):
        return Toolbox(env or self.env, Settings(**settings), scratch_dir=self.root / "s", screen=config)

    async def call(self, box=None, time_left=300.0, **args):
        return await (box or self.box).execute(ToolCall("i", "screen", {"settle": 0, **args}), time_left=time_left)

    async def test_look_only(self):
        r = await self.call()
        self.assertEqual(len(r.images), 1, r.text)
        self.assertTrue(r.images[0].startswith("data:image/png;base64,"))
        self.assertIn("1280x720", r.text)
        self.assertIn("trùng", r.text)
        self.assertEqual(self.server.auth, ["Bearer SECRET"])
        self.assertEqual(len(self.env.calls), 1)
        self.assertNotIn("SECRET", self.env.calls[0][0] + r.text)

    async def test_actions_and_change_report(self):
        r = await self.call(actions=[{"type": "click", "x": 10, "y": 20}, {"type": "type", "text": "Đỗ Thị\n'x'"}])
        self.assertIn("1. click (10,20): ok\n2. type", r.text)
        self.assertEqual(self.server.posts[1]["text"], "Đỗ Thị\n'x'")
        r = await self.call(actions=[{"type": "scroll", "dy": 3}])
        self.assertIn("KHÔNG đổi", r.text)
        self.server.picture = png(body=b"B")
        r = await self.call()
        self.assertIn("đổi 3.1%", r.text)
        self.assertIn("x=20 y=30 w=100 h=50", r.text)

    async def test_stops_at_rejected_action(self):
        r = await self.call(actions=[{"type": "click", "x": 1, "y": 1}, {"type": "click", "x": 666, "y": 1},
                                     {"type": "click", "x": 2, "y": 1}, {"type": "key", "keys": "enter"}])
        self.assertEqual(len(self.server.posts), 2)
        self.assertIn("2. click (666,1): LỖI: x ngoài màn hình", r.text)
        self.assertIn("CHƯA làm các thao tác sau đó: 3-4", r.text)
        self.assertEqual(len(r.images), 1)

    async def test_crop_zoom_mapping(self):
        r = await self.call(crop=[100, 50, 200, 100], zoom=2)
        self.assertIn("-crop 200x100+100+50 +repage", base64.b64decode(r.images[0].split(",")[1]).decode())
        self.assertIn("400x200", r.text)
        self.assertIn("x_màn_hình = 100 + x_ảnh × 0.5", r.text)
        r = await self.call(crop=[5000, 50, 200, 100])
        self.assertEqual(len(r.images), 1)
        self.assertIn("ngoài màn hình", r.text)

    async def test_bad_arguments_execute_nothing(self):
        for args in ({"actions": [{"type": "click", "x": 1, "y": 1}, {"type": "zap"}]}, {"actions": 5}, {"settle": "x"}):
            r = await self.call(**args)
            self.assertIn("Lỗi gọi screen", r.text)
        self.assertEqual(self.env.calls, [])
        await self.call(actions='[{"type": "key", "keys": "tab"}]')
        await self.call(actions={"type": "key", "keys": "tab"})
        self.assertEqual(len(self.server.posts), 2)

    async def test_screenshot_failure_still_reports_actions(self):
        self.server.picture = b"oops"
        r = await self.call(actions=[{"type": "click", "x": 1, "y": 1}])
        self.assertEqual(r.images, [])
        self.assertIn("1. click (1,1): ok", r.text)
        self.assertIn("không chụp được", r.text)

    async def test_missing_token(self):
        (self.root / "token").unlink()
        r = await self.call(actions=[{"type": "click", "x": 1, "y": 1}])
        self.assertIn("LỖI", r.text)
        self.assertEqual(r.images, [])

    async def test_xdotool_backend(self):
        bin_dir = self.root / "bin"
        (bin_dir / "shot").write_bytes(png(1280, 800))
        for name, body in (("xdotool", 'echo "$DISPLAY $*" >> "$FAKE_LOG"; [ "$2" != 13 ] || { echo "Can\'t open display" >&2; exit 1; }'),
                           ("import", f'o="${{@: -1}}"; cp {bin_dir}/shot "${{o#*:}}"')):
            (bin_dir / name).write_text(f"#!/bin/bash\n{body}\n")
            (bin_dir / name).chmod(0o755)
        box = self.toolbox(ScreenConfig("x", display=":5", width=1280, height=800, state_path=self.config.state_path))
        r = await self.call(box, actions=[{"type": "click", "x": 1, "y": 2}, {"type": "type", "text": "-a 'b"}])
        self.assertIn("2. type", r.text)
        self.assertEqual(len(r.images), 1, r.text)
        log = self.env.log.read_text()
        self.assertIn(":5 mousemove 1 2 click 1\n", log)
        self.assertIn("-- -a 'b", log)
        r = await self.call(box, actions=[{"type": "click", "x": 13, "y": 2}])
        self.assertIn("LỖI: Can't open display", r.text)

    async def test_reply_limit_executes_nothing(self):
        box = self.toolbox(self.config, max_images_in_context=1)
        box.begin_reply()
        self.assertEqual(len((await self.call(box)).images), 1)
        r = await self.call(box, actions=[{"type": "click", "x": 1, "y": 1}])
        self.assertIn("CHƯA", r.text)
        self.assertEqual(self.server.posts, [])

    async def test_time_limit_and_timeout(self):
        env = ScriptedEnv(error=RuntimeError("Command timed out after 9 seconds"))
        r = await self.call(self.toolbox(self.config, env), time_left=20, actions=[{"type": "wait", "seconds": 30}])
        self.assertIn("timeout -k 2 15 ", env.calls[0][0])
        self.assertIn("có thể đã", r.text)

    async def test_budget_leaves_time_for_the_screenshot(self):
        r = await self.call(time_left=11, actions=[{"type": "wait", "seconds": 30}, {"type": "click", "x": 1, "y": 1}])
        self.assertEqual(self.server.posts, [])
        self.assertIn("hết thời gian", r.text)
        self.assertEqual(len(r.images), 1)

    async def test_only_offered_when_configured(self):
        r = await self.call(Toolbox(self.env, Settings(), scratch_dir=self.root))
        self.assertIn("không có công cụ", r.text)
        self.assertEqual(tool_specs(None), TOOL_SPECS)
        names = [s["function"]["name"] for s in tool_specs(self.config)]
        self.assertEqual(names, ["run_shell", "view_image", "screen", "write_file", "finish"])
        self.assertLess(len(json.dumps(tool_specs(self.config), ensure_ascii=False)), 3500)


if __name__ == "__main__":
    unittest.main()

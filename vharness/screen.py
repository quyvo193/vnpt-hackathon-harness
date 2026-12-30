"""Desktop control for the `screen` tool: a list of actions, then a screenshot, in one container command.

Two backends, chosen from the task instruction: `xdotool` on a local X display, or an HTTP API. The host turns the
model's actions into steps (`plan_actions`); a small Python program in the container runs them, takes the screenshot,
compares it with the previous one and converts it (`build_command`, `parse_output`).
"""
from __future__ import annotations

import base64
import json
import math
import re
import shlex
from dataclasses import dataclass
from typing import Any

MAX_ACTIONS = 50
MAX_WAIT_SEC = 30
MAX_SCROLL = 50
HTTP_SCROLL_STEP = 10       # the service rejects a larger |dy|
TYPE_DELAY_MS = 20

SCREEN_SPEC: dict[str, Any] = {"type": "function", "function": {
    "name": "screen",
    "description": "Điều khiển màn hình desktop: làm lần lượt `actions` rồi trả về ảnh chụp mới (không có actions = chỉ chụp). "
                   "Gộp các thao tác liền nhau vào một lần gọi. Toạ độ là pixel của toàn màn hình. Dừng ở thao tác lỗi đầu tiên.",
    "parameters": {"type": "object", "properties": {
        "actions": {"type": "array", "items": {"type": "object", "properties": {
            "type": {"type": "string", "enum": ["click", "double_click", "right_click", "drag", "type", "key", "scroll", "wait"]},
            "x": {"type": "integer"}, "y": {"type": "integer"},
            "to_x": {"type": "integer", "description": "đích của drag"}, "to_y": {"type": "integer"},
            "button": {"type": "string", "enum": ["left", "middle", "right"]},
            "text": {"type": "string", "description": "cho type"},
            "keys": {"type": "array", "items": {"type": "string"},
                     "description": "cho key: một tổ hợp, ví dụ [\"ctrl\",\"a\"], [\"enter\"], [\"pagedown\"]"},
            "dy": {"type": "integer", "description": "cho scroll: số nấc, dương = xuống"},
            "seconds": {"type": "number", "description": "cho wait"}}, "required": ["type"]}},
        "crop": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4,
                 "description": "[x, y, w, h] vùng cần xem; bỏ trống = toàn màn hình"},
        "zoom": {"type": "number", "description": "1-4, phóng to vùng crop"},
        "settle": {"type": "number", "description": "giây chờ trước khi chụp, mặc định 0.5"}},
        "required": []}}}
CALL_SHAPE = ('{"actions": [{"type": "click", "x": 100, "y": 200}, {"type": "type", "text": "abc"}, '
              '{"type": "key", "keys": ["ctrl", "a"]}, {"type": "scroll", "x": 600, "y": 400, "dy": 5}]}')


@dataclass(frozen=True)
class ScreenConfig:
    mode: str                                   # "x" (xdotool) or "http"
    display: str = ":99"
    origin: str = ""                            # URL up to, not including, /v1/...
    token_path: str = "/app/.gui_token"         # in the container
    width: int | None = None                    # as stated by the instruction, when it does
    height: int | None = None
    state_path: str = "/tmp/.vh-screen.png"     # previous screenshot, in the container


def screen_mode(instruction: str) -> ScreenConfig | None:
    """Which desktop the task instruction describes; None for tasks without one."""
    text = instruction or ""
    size = re.search(r"(?<!\d)(\d{3,4})x(\d{3,4})(?!\d)", text)
    dimensions = {"width": int(size[1]), "height": int(size[2])} if size else {}
    url = re.search(r"(https?://[^\s`'\"<>()]+?)/v1/(?:screenshot|action)\b", text)
    if url:
        token = re.search(r"(?<![\w/:.])(/[\w./-]*token[\w.-]*\w|/[\w./-]*token)", text)
        return ScreenConfig("http", origin=url[1], **dimensions, **({"token_path": token[1]} if token else {}))
    display = re.search(r"DISPLAY\s*=\s*[\"']?(:\d+(?:\.\d+)?)", text)
    if display or re.search(r"\bxdotool\b", text):
        return ScreenConfig("x", display=display[1] if display else ":99", **dimensions)
    # Some instructions give only the service address and its token file, without naming the two endpoints.
    token = re.search(r"(?<![\w/:.])(/[\w./-]*token[\w.-]*\w|/[\w./-]*token)", text)
    origin = re.search(r"(https?://[\w.-]+:\d+)(?![\w.-]*/\w)", text)
    if token and origin and re.search(r"màn hình|desktop", text, re.IGNORECASE):
        return ScreenConfig("http", origin=origin[1], token_path=token[1], **dimensions)
    return None


class BadAction(Exception):
    """An action does not make sense; the message is for the model."""


@dataclass
class Plan:
    labels: list[str]                           # one per action, for the result text
    steps: list[dict[str, Any]]                 # {"action": index, "argv" | "post" | "sleep": ...}
    typed_chars: int = 0

    def seconds(self) -> float:
        """Generous estimate of the time the steps need."""
        return sum(step.get("sleep", 2) for step in self.steps) + self.typed_chars * 0.1


_MODIFIERS = {"ctrl": "ctrl", "control": "ctrl", "alt": "alt", "option": "alt", "shift": "shift",
              "super": "super", "win": "super", "meta": "super", "cmd": "super"}
_KEYSYMS = {"enter": "Return", "tab": "Tab", "esc": "Escape", "backspace": "BackSpace", "delete": "Delete", "space": "space",
            "up": "Up", "down": "Down", "left": "Left", "right": "Right", "home": "Home", "end": "End",
            "pageup": "Prior", "pagedown": "Next", "insert": "Insert", **{f"f{n}": f"F{n}" for n in range(1, 13)}}
_KEY_ALIASES = {"return": "enter", "escape": "esc", "del": "delete", "ins": "insert", "prior": "pageup", "next": "pagedown",
                "pgup": "pageup", "pgdn": "pagedown", "arrowup": "up", "arrowdown": "down", "arrowleft": "left",
                "arrowright": "right", " ": "space", "plus": "+", "minus": "-", "equal": "=", "equals": "=", "pagedn": "pagedown"}
_PUNCTUATION = dict(zip("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", (
    "exclam quotedbl numbersign dollar percent ampersand apostrophe parenleft parenright asterisk plus comma minus period "
    "slash colon semicolon less equal greater question at bracketleft backslash bracketright asciicircum underscore grave "
    "braceleft bar braceright asciitilde").split()))
_BUTTONS = {"left": "1", "middle": "2", "right": "3"}


def _number(action: dict[str, Any], name: str, default: float | None = None) -> float:
    value = action.get(name)
    if value is None and default is not None:
        return default
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise BadAction(f"thiếu `{name}`" if value is None else f"`{name}` phải là số")
    return number


def _point(action: dict[str, Any], config: ScreenConfig, x_name: str = "x", y_name: str = "y",
           default: tuple[float | None, float | None] = (None, None)) -> tuple[int, int]:
    x, y = round(_number(action, x_name, default[0])), round(_number(action, y_name, default[1]))
    # The service reports this itself; xdotool would silently clamp.
    if config.mode == "x" and config.width and config.height and not (0 <= x < config.width and 0 <= y < config.height):
        raise BadAction(f"({x},{y}) nằm ngoài màn hình {config.width}x{config.height}")
    return x, y


def _key_name(name: str) -> str:
    key = name.lower() if len(name) == 1 else re.sub(r"[_\s-]", "", name.lower())
    key = _KEY_ALIASES.get(key, key)
    if key in _KEYSYMS or key in _PUNCTUATION or (len(key) == 1 and key.isascii() and key.isalnum()):
        return key
    raise BadAction(f"phím `{name}` không hợp lệ; dùng ctrl/alt/shift/super rồi một phím: chữ, số, dấu, {', '.join(list(_KEYSYMS)[:15])}, f1..f12")


def _key_combos(value: Any) -> list[list[str]]:
    """["ctrl", "Home"], "ctrl+Home" -> [["ctrl", "home"]]; ["tab", "tab"] -> two presses."""
    parts: list[str] = []
    for item in value if isinstance(value, list) else [value]:
        if not isinstance(item, (str, int)) or isinstance(item, bool) or item == "":
            raise BadAction("`keys` phải là mảng tên phím, ví dụ [\"ctrl\", \"a\"]")
        text = str(item)
        # "ctrl++" is ctrl and the plus key.
        parts += [text] if len(text) == 1 else [p for p in re.split(r"(?<=[^+])\+", text) if p]
    modifiers = []
    while parts and parts[0].lower() in _MODIFIERS:
        modifiers.append(_MODIFIERS[parts.pop(0).lower()])
    if not parts:
        raise BadAction("`keys` cần một phím chính sau phím bổ trợ")
    if modifiers and len(parts) > 1:
        raise BadAction("mỗi tổ hợp chỉ có một phím chính; tách thành nhiều thao tác key")
    combos = []
    for part in parts:
        shifted = not modifiers and len(part) == 1 and part.isascii() and part.isupper()
        combos.append((["shift"] if shifted else modifiers) + [_key_name(part)])
    return combos


def _plan_action(action: dict[str, Any], config: ScreenConfig) -> tuple[str, list[dict[str, Any]], str]:
    """(label, steps, typed text) of one action."""
    kind = {"left_click": "click", "doubleclick": "double_click", "rightclick": "right_click", "press": "key", "sleep": "wait"}.get(
        str(action.get("type")), action.get("type"))
    http = config.mode == "http"

    if kind in ("click", "right_click", "double_click"):
        x, y = _point(action, config)
        button = "right" if kind == "right_click" else str(action.get("button") or "left").lower()
        if button not in _BUTTONS:
            raise BadAction("`button` phải là left, middle hoặc right")
        label = f"{kind} ({x},{y})" + (f" {button}" if button != "left" and kind == "click" else "")
        if http:
            body = {"type": "double_click" if kind == "double_click" else "click", "x": x, "y": y}
            if button != "left" and kind != "double_click":
                body["button"] = button
            return label, [{"post": body}], ""
        repeat = ["--repeat", "2", "--delay", "80"] if kind == "double_click" else []
        return label, [{"argv": ["xdotool", "mousemove", str(x), str(y), "click", *repeat, _BUTTONS[button]]}], ""

    if kind == "drag":
        x, y = _point(action, config)
        to_x, to_y = _point(action, config, "to_x", "to_y")
        button = str(action.get("button") or "left").lower()
        if button not in _BUTTONS:
            raise BadAction("`button` phải là left, middle hoặc right")
        label = f"drag ({x},{y})->({to_x},{to_y})"
        if http:
            body = {"type": "drag", "x": x, "y": y, "to_x": to_x, "to_y": to_y}
            return label, [{"post": body if button == "left" else {**body, "button": button}}], ""
        # Several moves: many toolkits start a drag only after seeing motion with the button held.
        moves = [part for i in range(1, 6) for part in
                 ("mousemove", str(round(x + (to_x - x) * i / 5)), str(round(y + (to_y - y) * i / 5)), "sleep", "0.05")]
        return label, [{"argv": ["xdotool", "mousemove", str(x), str(y), "mousedown", _BUTTONS[button], "sleep", "0.05",
                                 *moves, "mouseup", _BUTTONS[button]]}], ""

    if kind == "type":
        text = action.get("text")
        if not isinstance(text, (str, int, float)) or isinstance(text, bool) or text == "":
            raise BadAction("`text` phải là chuỗi khác rỗng")
        text = str(text)
        shown = " ".join(text[:40].split())
        step = ({"post": {"type": "type", "text": text}} if http else
                {"argv": ["xdotool", "type", "--delay", str(TYPE_DELAY_MS), "--", text]})
        return f"type \"{shown}{'…' if len(text) > 40 else ''}\"", [step], text

    if kind == "key":
        combos = _key_combos(action.get("keys") or action.get("key"))
        steps = [{"post": {"type": "key", "keys": combo}} if http else
                 {"argv": ["xdotool", "key", "+".join([*combo[:-1], _keysym(combo[-1])])]} for combo in combos]
        return "key " + " ".join("+".join(combo) for combo in combos), steps, ""

    if kind == "scroll":
        x, y = _point(action, config, default=((config.width or 1280) / 2, (config.height or 720) / 2))
        dy = round(_number(action, "dy"))
        if dy == 0:
            raise BadAction("`dy` phải khác 0 (dương = cuộn xuống)")
        dy = max(-MAX_SCROLL, min(MAX_SCROLL, dy))
        label = f"scroll ({x},{y}) dy={dy}"
        if not http:
            return label, [{"argv": ["xdotool", "mousemove", str(x), str(y), "click", "--repeat", str(abs(dy)), "--delay", "30",
                                     "5" if dy > 0 else "4"]}], ""
        sign, left, steps = (1 if dy > 0 else -1), abs(dy), []
        while left:
            part = min(left, HTTP_SCROLL_STEP)
            steps.append({"post": {"type": "scroll", "x": x, "y": y, "dy": sign * part}})
            left -= part
        return label, steps, ""

    if kind == "wait":
        seconds = _number(action, "ms") / 1000 if action.get("ms") is not None else _number(action, "seconds", 1)
        if seconds < 0:
            raise BadAction("`seconds` phải >= 0")
        if seconds >= 100:      # surely meant as milliseconds
            seconds /= 1000
        seconds = min(seconds, MAX_WAIT_SEC)
        return f"wait {seconds:g}s", [{"sleep": seconds}], ""

    raise BadAction("`type` phải là click, double_click, right_click, drag, type, key, scroll hoặc wait")


def _keysym(key: str) -> str:
    return _KEYSYMS.get(key) or _PUNCTUATION.get(key) or key


def plan_actions(actions: Any, config: ScreenConfig) -> Plan:
    """Validate every action before any of them runs; raises BadAction."""
    if isinstance(actions, str):
        try:
            actions = json.loads(actions) if actions.strip() else []
        except ValueError:
            pass
    if isinstance(actions, dict):
        actions = [actions]
    if actions is None:
        actions = []
    if not isinstance(actions, list):
        raise BadAction("`actions` phải là mảng các thao tác")
    if len(actions) > MAX_ACTIONS:
        raise BadAction(f"tối đa {MAX_ACTIONS} thao tác mỗi lần gọi")
    plan = Plan([], [])
    for index, action in enumerate(actions):
        try:
            if not isinstance(action, dict):
                raise BadAction("mỗi thao tác phải là object có `type`")
            label, steps, typed = _plan_action(action, config)
        except BadAction as exc:
            raise BadAction(f"thao tác {index + 1}: {exc}; chưa thao tác nào được thực hiện") from None
        plan.labels.append(label)
        plan.steps += [{"action": index, **step} for step in steps]
        plan.typed_chars += len(typed)
    return plan


# Runs in the container (Python 3, stdlib only). argv: this source, then the job, both base64.
_PROGRAM = r'''
import base64, json, os, shutil, struct, subprocess, sys, tempfile, time, urllib.error, urllib.request
job = json.loads(base64.b64decode(sys.argv[2]))
start = time.monotonic()
out = {"done": 0, "error": None, "shot_error": None}
env = dict(os.environ, LC_ALL="C.UTF-8", DISPLAY=job["display"])

class Failed(Exception):
    pass

def left():
    return job["budget"] - (time.monotonic() - start)

def run(argv):
    try:
        p = subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=max(2, left() + 5))
    except FileNotFoundError:
        raise Failed("container không có lệnh " + argv[0])
    except subprocess.TimeoutExpired:
        raise Failed("hết thời gian")
    if p.returncode:
        raise Failed((p.stderr or p.stdout).decode(errors="replace").strip()[:300] or "exit=%d" % p.returncode)
    return p.stdout

def http(path, body=None):
    try:
        with open(job["token"]) as f:
            token = f.read().strip()
    except OSError as e:
        raise Failed("không đọc được token: %s" % e)
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(job["origin"] + path, data=data, headers={
        "Authorization": "Bearer " + token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=max(3, min(20, left() + 5))) as r:
            answer = r.read()
    except urllib.error.HTTPError as e:
        answer = e.read()
        raise Failed(message(answer) or "HTTP %d %s" % (e.code, answer[:300].decode(errors="replace")))
    except OSError as e:
        raise Failed("không gọi được dịch vụ màn hình: %s" % e)
    if body is not None and message(answer):
        raise Failed(message(answer))
    return answer

def message(answer):
    try:
        error = json.loads(answer)["error"]
        return str(error.get("message") or error) if isinstance(error, dict) else str(error)
    except Exception:
        return None

def screenshot(path):
    if job["mode"] == "x":
        run(["import", "-window", "root", "png:" + path])
        with open(path, "rb") as f:
            data = f.read()
    else:
        for attempt in range(3):
            try:
                data = http("/v1/screenshot")
                break
            except Failed:
                if attempt == 2 or left() < 0:
                    raise
                time.sleep(0.5)
        with open(path, "wb") as f:
            f.write(data)
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise Failed(message(data) or "dịch vụ không trả về ảnh PNG")
    return struct.unpack(">II", data[16:24])

for i, step in enumerate(job["steps"]):
    try:
        if left() <= 0:
            raise Failed("hết thời gian, chưa làm thao tác này")
        if i:
            time.sleep(0.1)
        if "sleep" in step:
            time.sleep(max(0, min(step["sleep"], left())))
        elif "post" in step:
            http("/v1/action", step["post"])
        else:
            run(step["argv"])
    except Failed as e:
        out["error"] = str(e)
        out["done"] = step["action"]
        break
else:
    out["done"] = None

work = tempfile.mkdtemp()
try:
    time.sleep(max(0, min(job["settle"], left())))
    shot = work + "/shot.png"
    width, height = screenshot(shot)
    out["size"] = [width, height]
    x, y, w, h = 0, 0, width, height
    if job["crop"]:
        cx, cy, cw, ch = job["crop"]
        l, t, r, b = max(0, cx), max(0, cy), min(width, cx + cw), min(height, cy + ch)
        if r > l and b > t:
            x, y, w, h = l, t, r - l, b - t
        else:
            out["crop_outside"] = True
    scale = min(job["zoom"], job["max_side"] / max(w, h))
    sent = [max(1, round(w * scale)), max(1, round(h * scale))]
    options = ["+repage"]
    if (w, h) != (width, height):
        options += ["-crop", "%dx%d+%d+%d" % (w, h, x, y), "+repage"]
    if sent != [w, h]:
        options += ["-resize", "%dx%d!" % tuple(sent)]
    picture, mime = work + "/out.png", "image/png"
    run(["convert", shot, *options, "-strip", "-depth", "8", "png:" + picture])
    if os.path.getsize(picture) > job["max_bytes"]:
        run(["convert", picture, "-quality", "85", "jpeg:" + work + "/out.jpg"])
        picture, mime = work + "/out.jpg", "image/jpeg"
    with open(picture, "rb") as f:
        out["image"] = "data:%s;base64,%s" % (mime, base64.b64encode(f.read()).decode())
    out["area"], out["sent"] = [x, y, w, h], sent
    try:
        if os.path.exists(job["state"]):
            out["change"] = run(["convert", job["state"], shot, "-compose", "difference", "-composite", "-colorspace", "gray",
                                 "-threshold", "0", "-format", "%[fx:mean] %@", "info:"]).decode().split()[:2]
    except Failed:
        out["change"] = None
    shutil.copyfile(shot, job["state"])
except Failed as e:
    out["shot_error"] = str(e)
finally:
    shutil.rmtree(work, ignore_errors=True)
print("VHSCREEN " + base64.b64encode(json.dumps(out).encode()).decode() + " VHEND")
'''


def build_command(config: ScreenConfig, plan: Plan, *, settle: float, crop: tuple[int, int, int, int] | None, zoom: float,
                  max_side: int, max_bytes: int, budget: float) -> str:
    """The bash command; `budget` is how many seconds the actions may take before the screenshot is due."""
    job = {"mode": config.mode, "display": config.display, "origin": config.origin, "token": config.token_path,
           "state": config.state_path, "steps": plan.steps, "settle": settle, "crop": crop, "zoom": zoom,
           "max_side": max_side, "max_bytes": max_bytes, "budget": budget}
    source, encoded = (base64.b64encode(text.encode("utf-8", errors="replace")).decode() for text in (_PROGRAM, json.dumps(job)))
    run = "import sys, base64; exec(base64.b64decode(sys.argv[1]))"
    return f"exec python3 -c {shlex.quote(run)} {source} {encoded}"


def parse_output(output: str) -> dict[str, Any] | None:
    match = re.search(r"VHSCREEN ([A-Za-z0-9+/=]+) VHEND", output)
    return json.loads(base64.b64decode(match[1])) if match else None


def describe(result: dict[str, Any], plan: Plan) -> str:
    """The result text for the model."""
    lines = []
    failed = result["done"]
    for index, label in enumerate(plan.labels):
        if failed is not None and index == failed:
            lines.append(f"{index + 1}. {label}: LỖI: {result['error']}")
            rest = len(plan.labels) - index - 1
            if rest:
                lines.append(f"CHƯA làm các thao tác sau đó: {index + 2}" + (f"-{len(plan.labels)}" if rest > 1 else ""))
            break
        lines.append(f"{index + 1}. {label}: ok")
    if result["shot_error"]:
        lines.append(f"LỖI: không chụp được màn hình: {result['shot_error']}")
        return "\n".join(lines)

    change = result.get("change")
    if change:
        share = float(change[0])
        area = re.fullmatch(r"(\d+)x(\d+)\+(\d+)\+(\d+)", change[1])
        if share <= 0:
            lines.append("Màn hình KHÔNG đổi so với lần chụp trước.")
        else:
            where = f", trong vùng x={area[3]} y={area[4]} w={area[1]} h={area[2]}" if area else ""
            lines.append(f"Màn hình đổi {'dưới 0.1' if share < 0.001 else f'{share * 100:.1f}'}% so với lần chụp trước{where}.")

    (width, height), (x, y, w, h), (sent_w, sent_h) = result["size"], result["area"], result["sent"]
    if result.get("crop_outside"):
        lines.append("crop nằm ngoài màn hình nên trả về toàn màn hình.")
    if (x, y, sent_w, sent_h) == (0, 0, width, height):
        lines.append(f"Ảnh toàn màn hình {width}x{height}; toạ độ trên ảnh trùng toạ độ màn hình.")
    else:
        formula = "; ".join(f"{axis}_màn_hình = {f'{offset} + ' if offset else ''}{axis}_ảnh × {source / sent:.6g}"
                            for axis, offset, source, sent in (("x", x, w, sent_w), ("y", y, h, sent_h)))
        lines.append(f"Màn hình {width}x{height}; ảnh là vùng x={x} y={y} w={w} h={h}, gửi {sent_w}x{sent_h}. {formula}")
    return "\n".join(lines)

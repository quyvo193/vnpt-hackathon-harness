"""The tools the model can call, executed inside the task container.

Harbor's docker `exec` facts this module is built on (harbor 0.27.0):
- the command runs as `bash -c <command>`;
- stderr is merged into stdout and `ExecResult.stderr` is None; stdout is None when empty. Anything we
  parse is therefore wrapped in markers, because warnings can surround it;
- on timeout it raises RuntimeError("Command timed out after N seconds"), loses the output and only kills
  the docker client, so the process would live on in the container. Commands are therefore run under
  coreutils `timeout`, with Harbor's own timeout as a backstop;
- it returns only when stdout is closed, so a background child holding the pipe would block it. The
  model's commands therefore write to a file in the container, of which only head and tail are sent.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import os
import re
import shlex
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import screen as desktop
from .contracts import IMAGE_NOTES_FILE, Settings, ToolCall, ToolResult

OUTPUT_DIR = "/app/output"
DEFAULT_MAX_SIDE = 1280
HARD_MAX_SIDE = 2000
MAX_IMAGE_BYTES = 3_000_000        # 4 MB once base64-encoded
PDF_DPI = 150
IMAGE_TIMEOUT_SEC = 60
FILE_TIMEOUT_SEC = 30
SCREENSHOT_RESERVE_SEC = 5         # part of a `screen` call kept for the picture after the actions
MAX_CAPTURE_BYTES = 50_000_000     # a command printing more is stopped: trials share one Docker disk
MIN_TIME_LEFT_SEC = 3              # below this nothing is started any more
KILL_GRACE_SEC = 5                 # Harbor's timeout minus the in-container one
FALLBACK_CHUNK_BYTES = 45_000      # multiple of 3; one bash argument may not exceed 128 KB
TEXT_ONLY_REQUEST = 2              # this one request for an image that has a transcript is answered with text alone;
#                                    every other request gets the picture: nothing may lock the model out of it
REMINDER_NOTE_CHARS = 600          # of the saved note, repeated next to a picture that is sent again
TRANSCRIPT_RESULT_CHARS = 3000     # of a transcript in one tool result; all of it goes to IMAGE_NOTES_FILE
TRANSCRIPT_KEPT_CHARS = 20000      # of a transcript at all
NOTES_TIMEOUT_SEC = 10             # one append to IMAGE_NOTES_FILE
READER_GRACE_SEC = 10              # a transcription is given up this long after the reader's own timeout
TRANSCRIPT_HEADING = "Bản chép tự động (có thể sai; ký tự không chắc đánh dấu [?]):"


def _spec(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOL_SPECS: list[dict] = [
    _spec("run_shell",
          "Chạy lệnh bash trong container (root). Trả mã thoát và output; output dài bị cắt giữa. "
          "Mỗi lần gọi là shell mới, không giữ cd/biến.",
          {"command": {"type": "string"},
           "timeout_sec": {"type": "integer", "description": "Mặc định 60, tối đa 180"}},
          ["command"]),
    _spec("view_image",
          "Xem ảnh hoặc một trang PDF (\"a.pdf[0]\" là trang đầu). Kết quả kèm cách đổi toạ độ về ảnh gốc. "
          f"Mỗi lượt tối đa {Settings().max_images_in_context} ảnh.",
          {"path": {"type": "string"},
           "crop": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4,
                    "description": "[x, y, w, h] theo pixel ảnh gốc"},
           "max_side": {"type": "integer", "description": "Cạnh dài tối đa khi gửi, mặc định 1280, tối đa 2000"},
           "zoom": {"type": "number", "description": "1-4, phóng to vùng crop để đọc chữ nhỏ"}},
          ["path"]),
    _spec("write_file",
          "Tạo hoặc ghi đè file văn bản UTF-8 (script, JSON, CSV...); tự tạo thư mục cha.",
          {"path": {"type": "string", "description": "Đường dẫn tuyệt đối"}, "content": {"type": "string"}},
          ["path", "content"]),
    _spec("finish",
          "Kết thúc nhiệm vụ. Chỉ gọi khi kết quả đã ghi xong và đã kiểm tra.",
          {"summary": {"type": "string", "description": "Tóm tắt ngắn việc đã làm"}},
          ["summary"]),
]



def tool_specs(screen: desktop.ScreenConfig | None = None) -> list[dict]:
    """The tools to offer: with `screen` only for tasks that have a desktop."""
    return [*TOOL_SPECS[:2], desktop.SCREEN_SPEC, *TOOL_SPECS[2:]] if screen else list(TOOL_SPECS)


CALL_SHAPES = {
    "screen": desktop.CALL_SHAPE,
    "run_shell": '{"command": "ls -la /app", "timeout_sec": 60}',
    "view_image": '{"path": "/app/a.png", "crop": [x, y, w, h], "max_side": 1280, "zoom": 2} (chỉ path là bắt buộc)',
    "write_file": '{"path": "/app/output/a.json", "content": "..."}',
    "finish": '{"summary": "..."}',
}

# `Settings.repeat_error_hint`: answers to a bad call that repeats the previous bad call of the same tool. Showing the
# format again did not help the first time; from REPEAT_SHORT_FROM on the answer is the way out and nothing else.
REPEAT_SHORT_FROM = 4
REPEAT_HINT = ("Lần gọi {name} ngay trước đã bị từ chối vì đúng lý do này; gọi lại y như vậy sẽ lại bị từ chối. "
               "Hãy đổi cách làm: {way_out}")
REPEAT_SHORT = "Lần thứ {count} liên tiếp {name} bị từ chối: {error}. KHÔNG gọi lại như cũ. {way_out}"
REPEAT_WAY_OUT = "sửa đúng chỗ lỗi vừa nêu, hoặc làm việc này bằng cách khác (công cụ khác, chia nội dung thành phần nhỏ)."
# `write_file` without `content`: the model cannot get a long text through as an argument, so another route.
HEREDOC_WAY_OUT = ("đừng dùng write_file nữa, tạo file bằng run_shell với heredoc có nháy: "
                   "`{mkdir}cat > {path} <<'EOF'`, các dòng nội dung, rồi `EOF` trên một dòng riêng. File dài thì chia "
                   "thành nhiều lần gọi nhỏ, từ lần thứ hai dùng `>>` để nối thêm.")

_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_INVALID = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]")
_PAGE_SUFFIX = re.compile(r"(.+)\[(\d{1,5})\]", re.S)
_SIZE = re.compile(r"VHSIZE (\d+) (pdf|img) (\d+) (\d+) (\S+) ?(\w*)")
_IMAGE = re.compile(r"VHIMG (image/\w+) (\d+) (\d+) ([A-Za-z0-9+/=]+) VHEND")
_ERROR = re.compile(r"VHERR (\w+) ?(.*)", re.S)
# EXIF orientations that need correcting -> whether doing so swaps width and height.
_ORIENTATIONS = {"TopRight": False, "BottomRight": False, "BottomLeft": False,
                 "LeftTop": True, "RightTop": True, "RightBottom": True, "LeftBottom": True}
_PATH = re.compile(r"VHPATH (.*)")
_SOURCE = re.compile(r"VHSRC (.*)")


class _BadCall(Exception):
    """The arguments do not fit the tool; the message is shown to the model."""


class _ToolFailure(Exception):
    """The tool ran and failed; the message is shown to the model."""


class _ExecTimeout(Exception):
    """The command did not finish within its limit."""


def _sanitise(text: str | None) -> str:
    text = _ANSI.sub("", text or "").replace("\r\n", "\n").replace("\r", "\n")
    return _INVALID.sub("\ufffd", text)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return _join_cut(text, text, limit, f"đã cắt {len(text) - limit} ký tự ở giữa")


def _join_cut(head: str, tail: str, limit: int, note: str) -> str:
    keep_head = int(limit * 0.6)
    keep_tail = limit - keep_head
    return f"{head[:keep_head]}\n...[{note}]...\n{tail[max(0, len(tail) - keep_tail):]}"


def _capture_script(command: str, limit: int, token: str, max_bytes: int) -> str:
    """Run `command` with its output in a file; print `<token> <exit code> <size> <stopped 0|1>` and then the
    output, or its head and tail around a `<token>` line when it is larger than `max_bytes`.

    A watchdog kills the command once the file exceeds MAX_CAPTURE_BYTES. `timeout` leads a process group of its
    own, so that reaches everything this command started and nothing from earlier calls. The command stays in the
    foreground (bash would make a background one ignore SIGINT), hence the file telling the watchdog its pid.
    The command travels as base64, so that `pkill -f <text>` in it does not match the processes carrying it. `eval`
    rather than a script file keeps error messages ("bash: line 1: ...") free of a random path.
    Reads stop at the size measured first: a surviving child may still be appending, and `tail` would chase it.
    """
    file = f"/tmp/.{token}"
    head = int(max_bytes * 0.6)
    encoded = base64.b64encode(command.encode("utf-8")).decode()
    run = f'eval -- "$(echo {encoded} | base64 -d)"'
    return f"""f={file}; : >$f
( while sleep 0.25 && kill -0 $$; do
    [ $(wc -c <$f) -gt {MAX_CAPTURE_BYTES} ] || continue
    : >$f.stopped; p=$(cat $f.pid); kill -KILL -- -$p || kill -KILL $p; break
  done ) </dev/null >/dev/null 2>&1 & w=$!
( sh -c 'echo $PPID' >$f.pid; exec timeout -k 2 {limit} bash -c {shlex.quote(run)} ) </dev/null >$f 2>&1; c=$?
kill $w 2>/dev/null; wait $w 2>/dev/null
k=0; [ -e $f.stopped ] && k=1
s=$(wc -c 2>/dev/null <$f); s=$((s))
echo "{token} $c $s $k"
if [ $s -le {max_bytes} ]; then head -c {max_bytes} $f 2>/dev/null
else head -c {head} $f; printf '\\n%s\\n' {token}; tail -c +$((s-{max_bytes - head}+1)) $f | head -c {max_bytes - head}; fi
rm -f $f $f.pid $f.stopped"""


def _timeout_message(limit: int) -> str:
    return (f"TIMEOUT: lệnh bị dừng sau {limit}s. Việc lâu hãy chạy nền: "
            "`nohup <lệnh> > /tmp/log 2>&1 &` rồi xem /tmp/log.")


def _missing(name: str) -> str:
    return f"thiếu tham số bắt buộc `{name}`"


def _text_arg(args: dict[str, Any], name: str, *, allow_empty: bool = False) -> str:
    value = args.get(name)
    if value is None:
        raise _BadCall(_missing(name))
    if not isinstance(value, str):
        raise _BadCall(f"`{name}` phải là chuỗi")
    if not allow_empty and not value.strip():
        raise _BadCall(f"`{name}` đang rỗng")
    return value


def _number(value: Any, name: str) -> float:
    # Models often quote numbers, so numeric strings are accepted.
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        raise _BadCall(f"`{name}` phải là số")
    return number


def _number_arg(args: dict[str, Any], name: str, default: float) -> float:
    value = args.get(name)
    return default if value is None else _number(value, name)


def _crop_arg(args: dict[str, Any]) -> tuple[int, int, int, int] | None:
    value = args.get("crop")
    if value is None:
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if not isinstance(value, list) or len(value) != 4:
        raise _BadCall("`crop` phải là 4 số [x, y, w, h]")
    x, y, w, h = (round(_number(v, "crop")) for v in value)
    if w <= 0 or h <= 0:
        raise _BadCall("`crop` cần w > 0 và h > 0")
    return x, y, w, h


def _view_args(args: dict[str, Any]) -> tuple[str, tuple[int, int, int, int] | None, float, float]:
    """(path, crop, max_side, zoom) of a `view_image` call."""
    path = _text_arg(args, "path")
    crop = _crop_arg(args)
    max_side = min(max(_number_arg(args, "max_side", DEFAULT_MAX_SIDE), 16), HARD_MAX_SIDE)
    zoom = min(max(_number_arg(args, "zoom", 1), 1), 4)
    return path, crop, max_side, zoom


def _shell_path(path: str) -> str:
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


def _image_source_script(path: str) -> str:
    """Shell prologue: sets $in to something ImageMagick can read, whatever characters the path holds.

    ImageMagick gives meaning to `:`, `[`, `%` and `@` in file names, hence the symlink with a plain name.
    """
    match = _PAGE_SUFFIX.fullmatch(path)
    page_fallback = ""
    if match:
        page_fallback = f'[ -e "$src" ] || {{ src={_shell_path(match[1])}; page={int(match[2])}; }}\n'
    return f"""src={_shell_path(path)}; page=0
{page_fallback}[ -e "$src" ] || {{ echo "VHERR missing"; exit 0; }}
[ -d "$src" ] && {{ echo "VHERR dir"; exit 0; }}
src=$(realpath -- "$src")
d=$(mktemp -d) || {{ echo "VHERR failed mktemp"; exit 0; }}
trap 'rm -rf "$d"' EXIT
fail() {{ echo "VHERR $1 $(head -c 300 "$d/err")"; exit 0; }}
ext=$(printf %s "${{src##*.}}" | tr -cd 'A-Za-z0-9' | tr 'A-Z' 'a-z' | head -c 8)
if [ "$ext" = pdf ] || head -c 5 "$src" | grep -aq '^%PDF-'; then
  kind=pdf; in="$d/page.png"
  pdftoppm -r {PDF_DPI} -f $((page+1)) -l $((page+1)) -singlefile -png "$src" "$d/page" 2>"$d/err"
  [ -s "$in" ] || fail unreadable
else
  kind=img; ln -s "$src" "$d/in.${{ext:-img}}"; in="$d/in.${{ext:-img}}[$page]"
fi
"""


def _coordinate_formula(axis: str, offset: int, source: int, sent: int) -> str:
    prefix = f"{offset} + " if offset else ""
    return f"{axis}_gốc = {prefix}{axis}_ảnh × {source / sent:.6g}"


@dataclass
class _View:
    """One `view_image` call carried out: the picture and what the result says about it."""

    lines: list[str]
    url: str                    # data URL
    key: str                    # sha256 of the base64 payload: the same bytes are the same image, whatever the path
    label: str                  # path and crop, as the model asked for it
    source: tuple[str, int]     # resolved file and page: what the view counter counts
    unit: str                   # "file" | "trang", for the wording of that counter
    transcript: str = ""        # from the reader, for an image not seen before


@dataclass
class _Seen:
    """What is remembered of an image."""

    step: int                   # model reply that first asked for it; 0 when the loop does not say
    label: str
    requests: int = 1
    note: str = ""              # the model's reply that followed the picture: its own reading
    transcript: str = ""


class Toolbox:
    def __init__(self, environment, settings: Settings, *, scratch_dir: Path,
                 screen: desktop.ScreenConfig | None = None, reader=None):
        self._environment = environment
        self._settings = settings
        self._scratch_dir = Path(scratch_dir)
        self._images_in_reply: int | None = None     # None until begin_reply() is first called: no limit
        # Image memory (`Settings.image_memory`), for `view_image` only: a screenshot is stale by the next action.
        self._reader = reader if settings.image_memory else None   # transcripts are kept with the memory
        self._step = 0
        self._seen: dict[str, _Seen] = {}
        self._file_views: dict[tuple[str, int], int] = {}
        self._unread: list[str] = []                  # keys of pictures sent that the model has not answered yet
        self._readings: dict[str, asyncio.Task] = {}  # key -> transcription, shared by the calls that want it
        self.image_notes_written = False              # IMAGE_NOTES_FILE exists: the history may point the model to it
        self._started: dict[str, asyncio.Task] = {}   # call id -> `view_image` begun in begin_reply()
        # tool -> (error of its latest call, how many such calls in a row, in how many replies, the latest of them)
        self._bad_calls: dict[str, tuple[str, int, int, int | None]] = {}
        self._reply_no = 0
        self._handlers = {
            "run_shell": self._run_shell,
            "view_image": self._view_image,
            "write_file": self._write_file,
            "finish": self._finish,
        }
        self._screen_config = screen
        if screen:
            self._handlers["screen"] = self._screen

    def begin_reply(self, calls: list[ToolCall] | None = None, time_left: float | None = None) -> None:
        """Call before executing the tool calls of a model reply; restarts the per-reply image count.

        With a reader, the `view_image` calls that lead the reply are started here, so that their transcriptions
        run side by side instead of one after another; `execute` picks each one up in its turn, so results, their
        order and the image limit are as without it. A call that follows another tool is not started early: that
        tool may be the one creating the file.
        """
        self._images_in_reply = 0
        self._reply_no += 1
        for task in self._started.values():
            task.cancel()
        self._started = {}
        if self._reader is None or not calls or time_left is None or time_left < MIN_TIME_LEFT_SEC:
            return
        deadline = time.monotonic() + time_left
        for call in calls[:self._settings.max_images_in_context]:
            if call.name != "view_image" or not isinstance(call.arguments, dict) or call.id in self._started:
                break
            self._started[call.id] = asyncio.ensure_future(self._prepared(call.arguments, deadline))

    async def observe_reply(self, *, step: int, text: str | None, time_left: float | None = None) -> None:
        """Call with every model reply, before its tool calls. What the model says right after being shown
        pictures is its reading of them: that text becomes the note of each, and goes into IMAGE_NOTES_FILE."""
        self._step = step
        note = _truncate(_sanitise(text).strip(), self._settings.image_note_chars)
        if not note or not self._unread:      # an empty reply is asked again: the pictures wait for the next one
            return
        keys, self._unread = list(dict.fromkeys(self._unread)), []
        for key in keys:
            self._seen[key].note = note
        # One block for the pictures of a reply: they share the text, and it is long.
        shown = "\n".join(f"- {self._seen[key].label}" for key in keys)
        await self._save_notes(f"## Ảnh đã xem trước bước {step}\n{shown}\n{note}\n\n",
                               time.monotonic() + (NOTES_TIMEOUT_SEC + KILL_GRACE_SEC if time_left is None else time_left))

    async def execute(self, call: ToolCall, *, time_left: float) -> ToolResult:
        handler = self._handlers.get(call.name)
        if handler is None:
            return ToolResult(f"Lỗi: không có công cụ `{_sanitise(str(call.name))[:80]}`. "
                              f"Các công cụ: {', '.join(self._handlers)}.")
        started = self._started.pop(call.id, None)
        bad_before = self._bad_calls.pop(call.name, None)     # any other outcome of this tool ends the run
        try:
            if call.name == "finish" and not call.arguments and not call.raw_arguments.strip(" {}\n"):
                return await self._finish({}, 0)
            if call.arguments is None:
                raise _BadCall("arguments không phải JSON hợp lệ (có thể bị cụt vì quá dài; hãy chia nhỏ nội dung)")
            if not isinstance(call.arguments, dict):
                raise _BadCall("arguments phải là một object JSON")
            if time_left < MIN_TIME_LEFT_SEC and call.name != "finish":
                return ToolResult("Không chạy: hết thời gian của nhiệm vụ.")
            if started is not None:
                return await self._view_image(call.arguments, time.monotonic() + time_left, started)
            return await handler(call.arguments, time.monotonic() + time_left)
        except _BadCall as exc:
            return ToolResult(self._bad_call_text(call, str(exc), bad_before))
        except _ToolFailure as exc:
            return ToolResult(f"Lỗi {call.name}: {_sanitise(str(exc))}")
        except _ExecTimeout:
            return ToolResult(f"Lỗi {call.name}: quá thời gian, thao tác đã bị dừng.")
        except Exception as exc:
            return ToolResult(f"Lỗi {call.name}: {type(exc).__name__}: {_truncate(_sanitise(str(exc)), 1000)}")
        finally:
            if started is not None:
                started.cancel()      # no effect once it is done

    def _bad_call_text(self, call: ToolCall, error: str, before: tuple[str, int, int, int | None] | None) -> str:
        """The answer to a call whose arguments do not fit. A model that gets the same answer to the same mistake
        keeps making it (seen: 13 `write_file` calls without `content` up to the deadline), so a repeat is told
        that it is one and what to do instead, and a long run of them gets only that. The long answer goes first
        for REPEAT_SHORT_FROM - 1 replies: the calls of one reply were all written before any of their answers."""
        reply = self._reply_no if self._images_in_reply is not None else None    # None: the loop does not say
        count, replies = 1, 1
        if before and before[0] == error:
            count, replies = before[1] + 1, before[2] + (reply is None or reply != before[3])
        self._bad_calls[call.name] = (error, count, replies, reply)
        text = f"Lỗi gọi {call.name}: {error}. Cách gọi đúng: {CALL_SHAPES[call.name]}"
        if count < 2 or not getattr(self._settings, "repeat_error_hint", True):
            return text
        way_out = REPEAT_WAY_OUT
        if call.name == "write_file" and error == _missing("content"):
            path = call.arguments.get("path") if isinstance(call.arguments, dict) else None
            path = _sanitise(path) if isinstance(path, str) and not re.search(r"[\r\n]", path) else ""
            mkdir, target = "mkdir -p /thư/mục && ", "/thư/mục/file"     # write_file made the directory itself
            if 0 < len(path) <= 200:
                parent = path.rstrip("/").rpartition("/")[0]
                mkdir = f"mkdir -p {_shell_path(parent)} && " if parent not in ("", "~") else ""
                target = _shell_path(path)
            way_out = HEREDOC_WAY_OUT.format(mkdir=mkdir, path=target)
        if replies >= REPEAT_SHORT_FROM:
            return REPEAT_SHORT.format(count=count, name=call.name, error=error,
                                       way_out=way_out[0].upper() + way_out[1:])
        return f"{text}\n{REPEAT_HINT.format(name=call.name, way_out=way_out)}"

    async def output_dir_listing(self) -> str:
        script = f"cd {OUTPUT_DIR} 2>/dev/null && find -L . -type f -exec ls -laL {{}} + 2>/dev/null | head -n 200"
        try:
            _, stdout, _ = await self._exec(script, FILE_TIMEOUT_SEC, time.monotonic() + FILE_TIMEOUT_SEC + KILL_GRACE_SEC)
        except Exception:
            return ""
        # Lines of regular files start with "-"; this also skips warnings printed by docker compose.
        return "\n".join(line for line in _sanitise(stdout).splitlines() if line.startswith("-"))

    # -- container access ------------------------------------------------------------------------

    @staticmethod
    def _limit(wanted: float, deadline: float) -> int:
        """Seconds the command may run so that killing it still fits before the deadline."""
        return max(1, int(min(wanted, deadline - time.monotonic() - KILL_GRACE_SEC + 0.01)))

    async def _raw_exec(self, command: str, limit: int, deadline: float):
        """environment.exec with Harbor's timeout set as a backstop behind `limit`; timeouts become _ExecTimeout."""
        backstop = min(limit + KILL_GRACE_SEC, max(2, math.ceil(deadline - time.monotonic())))
        try:
            return await self._environment.exec(command, timeout_sec=backstop)
        except asyncio.TimeoutError as exc:
            raise _ExecTimeout() from exc
        except RuntimeError as exc:
            if "timed out" in str(exc):
                raise _ExecTimeout() from exc
            raise

    async def _exec(self, script: str, wanted_sec: float, deadline: float) -> tuple[int, str, str]:
        """Run one of our own scripts; returns (exit code, stdout, stderr) or raises _ExecTimeout."""
        limit = self._limit(wanted_sec, deadline)
        started = time.monotonic()
        result = await self._raw_exec(f"timeout -k 2 {limit} bash -c {shlex.quote(script)}", limit, deadline)
        stdout, stderr = result.stdout or "", result.stderr or ""
        # 124: `timeout` sent TERM; 137: it had to KILL. A command may also exit with these codes itself.
        if result.return_code in (124, 137) and time.monotonic() - started >= limit:
            raise _ExecTimeout()
        return result.return_code, stdout, stderr

    # -- tools -----------------------------------------------------------------------------------

    async def _run_shell(self, args: dict[str, Any], deadline: float) -> ToolResult:
        command = _text_arg(args, "command")
        settings = self._settings
        wanted = min(_number_arg(args, "timeout_sec", settings.shell_timeout_default_sec), settings.shell_timeout_max_sec)
        limit = self._limit(wanted, deadline)
        token = f"vh-{uuid.uuid4().hex}"
        keep = settings.tool_output_chars
        started = time.monotonic()
        try:
            result = await self._raw_exec(_capture_script(command, limit, token, 4 * keep), limit, deadline)
        except _ExecTimeout:
            return ToolResult(_timeout_message(limit))
        stdout, stderr = result.stdout or "", result.stderr or ""

        # Without the marker the wrapper itself did not run (container gone, no bash...): show what came back.
        code, body, separator = result.return_code, stdout, ""
        stopped = False
        match = re.search(rf"{token} (\d+) (\d+) ([01])\n", stdout)
        if match:
            code, size, stopped, body = int(match[1]), int(match[2]), match[3] == "1", stdout[match.end():]
            head, separator, tail = body.partition(f"\n{token}\n")
            if separator:
                total = "" if stopped else f"output dài {size} byte, "     # where a stop happens varies by run
                body = _join_cut(head, tail.rstrip("\n"), keep, f"{total}chỉ hiện phần đầu và phần cuối")
        if stderr.strip():
            body = f"{body.rstrip()}\n[stderr]\n{stderr}".lstrip("\n")
        # Slice first: sanitising is regex work over everything it is given.
        body = _sanitise(body if separator else _truncate(body.rstrip("\r\n"), keep))
        status = f"exit={code}"
        if stopped:
            status += (f"\nLệnh in ra vượt {MAX_CAPTURE_BYTES // 1_000_000} MB nên đã bị dừng; "
                       "hãy kiểm tra vòng lặp hoặc in ít lại.")
        elif code in (124, 137) and time.monotonic() - started >= limit:
            status = _timeout_message(limit)
        elif code in (137, 143) and not body.strip():
            status += "\nLệnh bị dừng bởi tín hiệu kill (có thể do chính kill/pkill trong lệnh, hoặc hết bộ nhớ)."
        return ToolResult(f"{status}\n{body}".rstrip("\n"))

    async def _view_image(self, args: dict[str, Any], deadline: float,
                          started: asyncio.Task | None = None) -> ToolResult:
        path = _view_args(args)[0]
        image_limit = self._settings.max_images_in_context
        if self._images_in_reply is not None and self._images_in_reply >= image_limit:
            return ToolResult(f"CHƯA xem {path}: mỗi lượt chỉ xem được tối đa {image_limit} ảnh. "
                              "Hãy gọi lại view_image cho ảnh này ở lượt sau.")
        if started is None:
            view = await self._prepare(args, deadline)
        else:
            view = await started
            if isinstance(view, Exception):
                raise view
        return await self._answer_view(view, deadline)

    async def _prepared(self, args: dict[str, Any], deadline: float) -> _View | Exception:
        """`_prepare` as a task that may end with nobody waiting for it: a failure is its result."""
        try:
            return await self._prepare(args, deadline)
        except Exception as exc:
            return exc

    async def _prepare(self, args: dict[str, Any], deadline: float) -> _View:
        """The part of `view_image` that needs nothing from the calls before it: the picture, and for one not seen
        before its transcription."""
        view = await self._render(*_view_args(args), deadline)
        if self._reader is not None and view.key not in self._seen:
            view.transcript = await self._transcript(view, deadline)
        return view

    async def _transcript(self, view: _View, deadline: float) -> str:
        """The reader's text for the picture, "" when it has none. One request per image, however many calls wait."""
        task = self._readings.get(view.key)
        if task is None:
            task = self._readings[view.key] = asyncio.ensure_future(self._read(view, deadline))
        return await asyncio.shield(task)     # a caller that is cancelled must not take the others' answer along

    async def _read(self, view: _View, deadline: float) -> str:
        left = deadline - time.monotonic()
        limit = max(1.0, min(left, self._settings.transcribe_timeout_sec + READER_GRACE_SEC))
        try:
            text = await asyncio.wait_for(self._reader.read(view.url, label=view.label, time_left=left), limit)
        except Exception:     # the reader is an extra: the picture itself still goes to the model
            return ""
        if not isinstance(text, str):
            return ""
        return _sanitise(text[:TRANSCRIPT_KEPT_CHARS]).strip()

    async def _answer_view(self, view: _View, deadline: float) -> ToolResult:
        """In the order of the calls: count the view and send the picture, with what was noted of it before.

        Only an image that has a transcript is answered once without the picture (TEXT_ONLY_REQUEST)."""
        lines = list(view.lines)
        if self._settings.image_memory:
            views = self._file_views[view.source] = self._file_views.get(view.source, 0) + 1
            counter = f"Lượt xem thứ {views} của {view.unit} này trong nhiệm vụ (tính cả các vùng cắt)."
            seen = self._seen.get(view.key)
            if seen is None:
                seen = self._seen[view.key] = _Seen(self._step, view.label, transcript=view.transcript)
                if seen.transcript:
                    await self._save_notes(
                        f"## Bản chép tự động: {seen.label} (bước {seen.step})\n{seen.transcript}\n\n", deadline)
                    lines += self._transcript_lines(seen)
            else:
                seen.requests += 1
                when = f"ở bước {seen.step} (hiện là bước {self._step})" if seen.step else "trước đó"
                if seen.label != view.label:
                    when += f", khi đó là {seen.label}"
                if seen.transcript and seen.requests == TEXT_ONLY_REQUEST:
                    recall = [lines[0], f"ĐÃ XEM đúng ảnh này {when}; lần này trả lại phần chữ đã có, chưa gửi ảnh."]
                    if seen.note:
                        recall += ["Lời bạn viết ngay sau khi xem:", seen.note]
                    recall += self._transcript_lines(seen)
                    recall += ["Còn thiếu chi tiết nào thì crop đúng vùng đó và zoom; gọi lại y hệt sẽ nhận ảnh.", counter]
                    return ToolResult("\n".join(recall))
                lines.append(f"Đúng ảnh này đã xem {when}.")
                if seen.note:
                    note = seen.note
                    if len(note) > REMINDER_NOTE_CHARS:
                        note = f"{note[:REMINDER_NOTE_CHARS]}… [đã lược {len(note) - REMINDER_NOTE_CHARS} ký tự]"
                    lines += ["Lời bạn viết ngay sau khi xem lần đó:", note]
            lines.append(counter)
            self._unread.append(view.key)
        if self._images_in_reply is not None:
            self._images_in_reply += 1
        return ToolResult("\n".join(lines), images=[view.url])

    def _transcript_lines(self, seen: _Seen) -> list[str]:
        """The transcript as it goes into a tool result: its head when it is long, every result is resent."""
        text = seen.transcript
        if len(text) > TRANSCRIPT_RESULT_CHARS:
            rest = f"; bản đầy đủ ở `{IMAGE_NOTES_FILE}`" if self.image_notes_written else ""
            text = f"{text[:TRANSCRIPT_RESULT_CHARS]}\n[… bản chép bị cắt, còn {len(text) - TRANSCRIPT_RESULT_CHARS} ký tự{rest} …]"
        return [TRANSCRIPT_HEADING, text]

    def forget_newest_image(self) -> None:
        """The newest picture never reached the model (the gateway refused the request with it, and the history
        took it out): no note is to be taken for it, and a first view of it is as if it had not happened."""
        if not self._unread:
            return
        key = self._unread.pop()
        seen = self._seen.get(key)
        if seen is not None and seen.requests == 1 and key not in self._unread:
            del self._seen[key]

    async def close(self) -> None:
        """Stop what may still be running for `view_image` (transcriptions, calls begun early) and wait for it to
        end, so that nothing outlives the trial. Never raises."""
        tasks = [task for task in (*self._started.values(), *self._readings.values()) if not task.done()]
        self._started = {}
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._readings = {key: task for key, task in self._readings.items() if task.done() and not task.cancelled()}

    async def _save_notes(self, text: str, deadline: float) -> None:
        """Append to IMAGE_NOTES_FILE in the container. Best effort: the file is a convenience for the model, the
        memory itself is here."""
        deadline = min(deadline, time.monotonic() + NOTES_TIMEOUT_SEC + KILL_GRACE_SEC)
        if deadline - time.monotonic() < MIN_TIME_LEFT_SEC:
            return
        data = text.encode("utf-8", errors="replace")
        try:
            for start in range(0, len(data), FALLBACK_CHUNK_BYTES):
                chunk = base64.b64encode(data[start:start + FALLBACK_CHUNK_BYTES]).decode()
                code, _, _ = await self._exec(
                    f"printf %s '{chunk}' | base64 -d >> {shlex.quote(IMAGE_NOTES_FILE)}", NOTES_TIMEOUT_SEC, deadline)
                if code != 0:
                    return
            self.image_notes_written = True
        except Exception:
            pass

    async def _render(self, path: str, crop: tuple[int, int, int, int] | None, max_side: float, zoom: float,
                      deadline: float) -> _View:
        source = _image_source_script(path)
        output = await self._image_exec(path, source + (
            "size=$(identify -format '%w %h %m %[orientation]\\n' \"$in\" 2>\"$d/err\" | head -n 1)\n"
            '[ -n "$size" ] || fail unreadable\n'
            'echo "VHSIZE $page $kind $size"\n'
            'echo "VHSRC $src"\n'), deadline)
        match = _SIZE.search(output)
        if not match or match[5] in ("TXT", "TEXT"):
            raise _ToolFailure(f"{path} không phải ảnh. File văn bản hãy đọc bằng run_shell.")
        page, is_pdf, width, height = int(match[1]), match[2] == "pdf", int(match[3]), int(match[4])
        resolved = _SOURCE.search(output)
        oriented = not is_pdf and match[6] in _ORIENTATIONS
        if oriented and _ORIENTATIONS[match[6]]:
            width, height = height, width

        x, y, w, h = 0, 0, width, height
        if crop:
            left, top = max(0, crop[0]), max(0, crop[1])
            right, bottom = min(width, crop[0] + crop[2]), min(height, crop[1] + crop[3])
            if right <= left or bottom <= top:
                raise _ToolFailure(f"crop {list(crop)} nằm ngoài ảnh; ảnh gốc {width}x{height}.")
            x, y, w, h = left, top, right - left, bottom - top
        scale = min(zoom, max_side / max(w, h))
        sent_w, sent_h = max(1, round(w * scale)), max(1, round(h * scale))

        options = "+repage" if is_pdf else "-auto-orient +repage"
        if crop:
            options += f" -crop {w}x{h}+{x}+{y} +repage"
        options += " -background white -alpha remove"
        if (sent_w, sent_h) != (w, h):
            options += f" -resize '{sent_w}x{sent_h}!'"
        # No date chunks in the PNG: the same picture has to give the same bytes, the image memory goes by their hash.
        output = await self._image_exec(path, source + f"""out="$d/out.png"; mime=image/png
convert "$in" {options} -strip -depth 8 -define png:exclude-chunks=date,time png:"$out" 2>"$d/err"
[ -s "$out" ] || fail unreadable
if [ "$(wc -c < "$out")" -gt {MAX_IMAGE_BYTES} ]; then
  convert "$out" -quality 85 jpeg:"$d/out.jpg" 2>"$d/err"
  out="$d/out.jpg"; mime=image/jpeg
  [ -s "$out" ] || fail unreadable
  [ "$(wc -c < "$out")" -le {MAX_IMAGE_BYTES} ] || {{ echo "VHERR big"; exit 0; }}
fi
echo "VHIMG $mime $(identify -format '%w %h\\n' "$out" 2>/dev/null | head -n 1) $(base64 -w0 "$out") VHEND"
""", deadline)
        match = _IMAGE.search(output)
        if not match:
            raise _ToolFailure(f"không chuyển được {path} thành ảnh: {output[:300]}")
        sent_w, sent_h = int(match[2]), int(match[3])

        lines = [f"{path} (PDF trang {page + 1}, dựng ở {PDF_DPI} dpi)" if is_pdf else path,
                 f"Ảnh gốc {width}x{height}; ảnh gửi {sent_w}x{sent_h}; tỉ lệ gửi/gốc {sent_w / w:.6g}"]
        if oriented:
            lines.append(f"Ảnh đã xoay thẳng theo EXIF: mọi toạ độ, kể cả crop, tính trên ảnh đã xoay {width}x{height}.")
        if crop:
            lines.append(f"Vùng cắt trên ảnh gốc: x={x} y={y} w={w} h={h}")
        if zoom > scale + 1e-9 and zoom > 1:
            lines.append(f"zoom {zoom:g} bị giới hạn bởi max_side={max_side:g}; muốn to hơn hãy cắt vùng nhỏ hơn.")
        if (x, y, sent_w, sent_h) == (0, 0, w, h):
            lines.append("Toạ độ trên ảnh gửi trùng với ảnh gốc.")
        else:
            lines.append(f"Đổi toạ độ: {_coordinate_formula('x', x, w, sent_w)}; {_coordinate_formula('y', y, h, sent_h)}")
        label = f"{path} [crop x={x} y={y} w={w} h={h}]" if crop else path
        return _View(lines, f"data:{match[1]};base64,{match[4]}", hashlib.sha256(match[4].encode()).hexdigest(),
                     label, (resolved[1] if resolved else path, page), "trang" if is_pdf else "file")

    async def _screen(self, args: dict[str, Any], deadline: float) -> ToolResult:
        crop = _crop_arg(args)
        zoom = min(max(_number_arg(args, "zoom", 1), 1), 4)
        try:
            plan = desktop.plan_actions(args.get("actions"), self._screen_config)
        except desktop.BadAction as exc:
            raise _BadCall(str(exc)) from None
        settle = min(max(_number_arg(args, "settle", 0.5 if plan.steps else 0), 0), 10)
        image_limit = self._settings.max_images_in_context
        if self._images_in_reply is not None and self._images_in_reply >= image_limit:
            return ToolResult(f"CHƯA làm gì: mỗi lượt chỉ nhận được tối đa {image_limit} ảnh. Hãy gọi lại screen ở lượt sau.")

        wanted = min(IMAGE_TIMEOUT_SEC + plan.seconds() + settle, self._settings.shell_timeout_max_sec)
        limit = self._limit(wanted, deadline)
        command = desktop.build_command(
            self._screen_config, plan, settle=settle, crop=crop, zoom=zoom, max_side=DEFAULT_MAX_SIDE,
            max_bytes=MAX_IMAGE_BYTES, budget=max(1, limit - SCREENSHOT_RESERVE_SEC))
        try:
            code, stdout, stderr = await self._exec(command, wanted, deadline)
        except _ExecTimeout:
            raise _ToolFailure("quá thời gian; một phần thao tác có thể đã được thực hiện, "
                               "hãy gọi screen không kèm actions để xem màn hình") from None
        result = desktop.parse_output(stdout)
        if result is None:
            raise _ToolFailure(f"exit={code} {(stdout + stderr)[-500:]}")
        images = [result["image"]] if result.get("image") and not result["shot_error"] else []
        if images and self._images_in_reply is not None:
            self._images_in_reply += 1
        return ToolResult(_sanitise(desktop.describe(result, plan)), images=images)

    async def _image_exec(self, path: str, script: str, deadline: float) -> str:
        code, stdout, stderr = await self._exec(script, IMAGE_TIMEOUT_SEC, deadline)
        error = _ERROR.search(stdout)
        if error:
            raise _ToolFailure({
                "missing": f"Không tìm thấy file {path}.",
                "dir": f"{path} là thư mục, không phải ảnh.",
                "big": "ảnh vượt 4 MB; hãy giảm max_side hoặc dùng crop.",
                "unreadable": f"không đọc được {path} như ảnh (sai định dạng, hỏng, hoặc không có trang này). {error[2].strip()}",
            }.get(error[1], error[2].strip()))
        if code != 0:
            raise _ToolFailure(f"exit={code} {(stdout + stderr)[:300]}")
        return stdout

    async def _write_file(self, args: dict[str, Any], deadline: float) -> ToolResult:
        path = _text_arg(args, "path")
        if isinstance(args.get("content"), (dict, list)):     # models often inline the object for a .json target
            args = {**args, "content": json.dumps(args["content"], ensure_ascii=False, indent=2)}
        data = _text_arg(args, "content", allow_empty=True).encode("utf-8", errors="replace")

        # `docker cp` resolves relative paths from / and copies *into* an existing directory, so settle both here.
        target = await self._file_exec(
            f'p={_shell_path(path)}\n'
            'case "$p" in */) echo "đường dẫn là thư mục"; exit 1;; esac\n'
            '[ -d "$p" ] && { echo "đường dẫn là thư mục"; exit 1; }\n'
            'p=$(realpath -m -- "$p") && mkdir -p -- "$(dirname -- "$p")" && echo "VHPATH $p"', deadline)
        match = _PATH.search(target)
        if not match:
            raise _ToolFailure(f"không xác định được đường dẫn {path}")
        target = match[1]

        try:
            await self._upload(data, target, deadline)
        except Exception:
            await self._write_through_exec(data, target, deadline)
        return ToolResult(f"Đã ghi {len(data)} byte vào {target}")

    async def _upload(self, data: bytes, target: str, deadline: float) -> None:
        self._scratch_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=self._scratch_dir, prefix="upload-")
        try:
            with os.fdopen(fd, "wb") as file:
                file.write(data)
            os.chmod(name, 0o644)     # the mode is copied into the container; mkstemp's 0600 would hide outputs
            await asyncio.wait_for(self._environment.upload_file(name, target),
                                   timeout=max(1.0, min(FILE_TIMEOUT_SEC, deadline - time.monotonic())))
        finally:
            Path(name).unlink(missing_ok=True)

    async def _write_through_exec(self, data: bytes, target: str, deadline: float) -> None:
        quoted = shlex.quote(target)
        for start in range(0, max(1, len(data)), FALLBACK_CHUNK_BYTES):
            chunk = base64.b64encode(data[start:start + FALLBACK_CHUNK_BYTES]).decode()
            await self._file_exec(f"printf %s '{chunk}' | base64 -d {'>>' if start else '>'} {quoted}", deadline)

    async def _file_exec(self, script: str, deadline: float) -> str:
        code, stdout, stderr = await self._exec(script, FILE_TIMEOUT_SEC, deadline)
        if code != 0:
            raise _ToolFailure(f"không ghi được file (exit={code}): {(stdout + stderr).strip()[:500]}")
        return stdout

    async def _finish(self, args: dict[str, Any], deadline: float) -> ToolResult:
        summary = "" if args.get("summary") is None else _text_arg(args, "summary", allow_empty=True)
        return ToolResult("Đã ghi nhận hoàn thành.", is_finish=True, finish_summary=summary)

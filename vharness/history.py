"""Conversation state sent to the model each turn, with safe elision of old material.

Messages are never removed or reordered: only their content shrinks, so every `tool_call`
keeps its answer and the gateway keeps accepting the request.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Callable, Iterable

from .contracts import IMAGE_NOTES_FILE, Settings, ToolCall, ToolResult

IMAGE_CHARS = 4000
PROTECTED_HEAD = 2          # system prompt + instruction
COMPACT_KEEP_LAST = 6
EMERGENCY_KEEP_LAST = 4
TAIL_KEEP_LAST = 2          # what compact() leaves alone even when the kept tail alone is over the budget
LONG_TEXT = 500             # assistant content / call arguments longer than this get shortened
SHORT_TOOL_RESULT = 200     # shorter results are kept: a placeholder would not save anything
READING_RESULT_CHARS = 1500  # a `run_shell` result longer than this is data the model reads (a document, a table)
READING_LONG = 1000         # a reading digest longer than this is first shortened to READING_KEEP, head and tail
READING_KEEP = 800

# Every replacement below is shorter than the threshold that triggers it, which is what makes
# repeated compaction idempotent.
IMAGE_DROPPED = "[Ảnh cũ đã bị lược để tiết kiệm ngữ cảnh; cần thì gọi lại view_image.]"
# For a `view_image` picture once the notes file exists: says where the earlier reading of it is.
IMAGE_DROPPED_NOTED = (f"[Ảnh cũ đã bị lược; điều bạn đã đọc từ ảnh nằm trong `{IMAGE_NOTES_FILE}`. "
                       "Còn thiếu chi tiết thì gọi view_image với crop đúng vùng đó.]")
IMAGE_REJECTED = "[Ảnh này không gửi được nên bạn CHƯA thấy nó; hãy xem lại với max_side nhỏ hơn hoặc crop.]"
SCREENSHOT_DROPPED = "[Ảnh màn hình cũ đã bị lược; cần thì gọi screen để xem màn hình hiện tại.]"
NOT_EXECUTED = "Lệnh này không được thực thi."


def _is_image(part: dict[str, Any]) -> bool:
    return part.get("type") == "image_url"


def _replace_image(part: dict[str, Any], text: str) -> None:
    part.clear()
    part.update(type="text", text=text)


def _content_chars(content: Any) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(IMAGE_CHARS if _is_image(p) else len(p.get("text") or "") for p in content)
    return 0


def _message_chars(message: dict[str, Any]) -> int:
    total = _content_chars(message.get("content")) + len(message.get("reasoning_content") or "")
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        total += len(function.get("name") or "") + len(function.get("arguments") or "")
    return total


def _shorten(text: str, keep: int) -> str:
    return f"{text[:keep]}… [đã lược {len(text) - keep} ký tự]"


def _drop_reasoning(message: dict[str, Any]) -> bool:
    return bool(message.pop("reasoning_content", None))


def _elide_tool_result(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if message["role"] != "tool":
        return False
    has_image = isinstance(content, list) and any(_is_image(p) for p in content)
    if not has_image and _content_chars(content) <= SHORT_TOOL_RESULT:
        return False
    texts = [content] if isinstance(content, str) else [p.get("text") or "" for p in content]
    dropped = sum(map(len, texts))
    message["content"] = (
        f"[Đã lược kết quả cũ ({dropped} ký tự{' và ảnh' if has_image else ''}). Cần thì đọc lại dữ liệu; "
        "KHÔNG chạy lại lệnh làm thay đổi trạng thái (nộp, duyệt, gửi...).]"
    )
    return True


def _clip_tool_result(message: dict[str, Any]) -> bool:
    """Milder than eliding: keep the head and tail of a long result."""
    if message["role"] != "tool":
        return False
    content = message.get("content")
    if isinstance(content, str):
        message["content"] = _clip(content)
        return message["content"] != content
    changed = False
    for part in content:
        text = part.get("text") or ""
        if text and _clip(text) != text:
            part["text"] = _clip(text)
            changed = True
    return changed


def _clip(text: str) -> str:
    if len(text) <= 2000:
        return text
    return f"{text[:900]}\n[… đã lược {len(text) - 1500} ký tự ở giữa; cần thì đọc lại từng phần nhỏ …]\n{text[-600:]}"


def _shorten_content(message: dict[str, Any], role: str = "assistant") -> bool:
    content = message.get("content")
    if message["role"] != role or not isinstance(content, str) or len(content) <= LONG_TEXT:
        return False
    message["content"] = _shorten(content, 300)
    return True


def _shorten_reading(message: dict[str, Any]) -> bool:
    """Milder than _shorten_content, for a reading digest: both ends stay, like in the digest itself."""
    content = message.get("content")
    if not isinstance(content, str) or len(content) <= READING_LONG:
        return False
    head = READING_KEEP * 2 // 5
    message["content"] = f"{content[:head]} [… đã lược {len(content) - READING_KEEP} ký tự …] {content[-(READING_KEEP - head):]}"
    return True


def _argument_placeholder(text: str) -> str:
    """Stands in for a whole value, so that a copy of it can never pass for the real content."""
    start = " ".join(text[:60].split())
    return f"<<<ĐÃ LƯỢC {len(text)} ký tự, KHÔNG phải nội dung thật; phần đầu: {start}>>>"


def _shorten_argument(value: Any) -> Any:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return _argument_placeholder(text) if len(text) > 200 else value


def _shorten_arguments(message: dict[str, Any]) -> bool:
    """Shrink long call arguments (typically write_file content), leaving a valid JSON object."""
    changed = False
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        raw = function.get("arguments") or ""
        if len(raw) <= LONG_TEXT:
            continue
        try:
            args = json.loads(raw)
        except ValueError:
            args = None
        short = ""
        if isinstance(args, dict):
            args = {k: _shorten_argument(v) for k, v in args.items()}
            short = json.dumps(args, ensure_ascii=False)
        if not short or len(short) > LONG_TEXT:
            short = json.dumps({"_da_luoc": _argument_placeholder(raw)}, ensure_ascii=False)
        function["arguments"] = short
        changed = True
    return changed


class History:
    def __init__(self, system_prompt: str, instruction: str, settings: Settings, *,
                 image_notes_exist: Callable[[], bool] | None = None):
        """`image_notes_exist` tells whether IMAGE_NOTES_FILE has been written (the toolbox knows)."""
        self._settings = settings
        self._image_notes_exist = image_notes_exist
        self._messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
        ]
        self._pending: list[str] = []   # tool_call ids of the last assistant message without an answer yet
        self._screen_results: set[int] = set()  # indexes of messages holding results of the `screen` tool
        self._sent_chars: int | None = None     # approx_chars() of the last request
        self._data_arrived = False              # a result since the latest reply delivered data to read
        self._readings: set[int] = set()        # id() of the replies whose content is a reading digest

    def messages(self) -> list[dict]:
        """The request to send. Its size is remembered: compact() pairs it with the token count reported for it."""
        self._sent_chars = self.approx_chars()
        return copy.deepcopy(self._messages)

    def add_assistant(self, message: dict) -> None:
        self._close_pending()
        message = copy.deepcopy(message)
        if not getattr(self._settings, "keep_reasoning_in_history", False):
            reasoning = message.pop("reasoning_content", None)
            digest = getattr(self._settings, "reasoning_digest_chars", 0)
            # Right after data arrived the reasoning is the model's reading of it, figures included: keep more.
            reading = self._data_arrived and 0 < digest < getattr(self._settings, "reading_digest_chars", 0)
            if reading:
                digest = self._settings.reading_digest_chars
            if digest > 0 and isinstance(reasoning, str) and reasoning.strip() and not message.get("content"):
                text = reasoning.strip()
                if len(text) > digest:
                    head = digest * 2 // 5
                    text = f"{text[:head]} […] {text[-(digest - head):]}"
                message["content"] = text
                if reading:
                    self._readings.add(id(message))     # messages are never removed, so the id stays theirs
        self._data_arrived = False
        self._messages.append(message)
        self._pending = [call["id"] for call in message.get("tool_calls") or []]

    def add_tool_result(self, call: ToolCall, result: ToolResult) -> None:
        """Answer one call of the last assistant message; ValueError when it is unknown or already answered."""
        if call.id not in self._pending:
            raise ValueError(f"tool_call_id {call.id!r} is not awaiting a result")
        self._pending.remove(call.id)
        content: Any = result.text
        if result.images:
            content = [{"type": "image_url", "image_url": {"url": url}} for url in result.images]
            content.append({"type": "text", "text": result.text})
        self._messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        # A screenshot is not such data: desktop tasks have many, and each is stale by the next action.
        if (call.name == "view_image" and result.images) or (
                call.name == "run_shell" and len(result.text) > READING_RESULT_CHARS):
            self._data_arrived = True
        if call.name == "screen":
            self._screen_results.add(len(self._messages) - 1)
            unseen = len(self._image_parts(self._seen_count(), screen=True))
            self._drop_oldest(self._image_parts(screen=True), max(self._settings.max_screenshots_in_context, unseen),
                              SCREENSHOT_DROPPED)
        else:
            self._drop_oldest(self._image_parts(screen=False), self._settings.max_images_in_context,
                              self._image_dropped())

    def add_user(self, text: str) -> None:
        """Add a user turn, merged into a preceding user message: some chat templates reject two in a row."""
        self._close_pending()
        last = self._messages[-1]
        if last["role"] == "user":
            last["content"] += f"\n\n{text}"
            return
        self._messages.append({"role": "user", "content": text})

    def approx_chars(self) -> int:
        return sum(map(_message_chars, self._messages))

    def compact(self, last_prompt_tokens: int) -> bool:
        """Shrink old messages when the next prompt would be over budget; True if anything changed.

        The next prompt is estimated from the tokens reported for the last one, scaled by how much the history grew.
        Aims at 60% of the budget with messages older than the kept tail. If that leaves the history over the
        budget itself, the tail is shortened too. Results the model has not been sent yet are clipped at most:
        dropping them would make it ask for the same data again. Reading digests (`Settings.reading_digest_chars`)
        go last in each part and only down to READING_KEEP; they are cut like any other reply only when the history
        is still over the budget after all of that.
        """
        budget = self._settings.context_budget_tokens
        if last_prompt_tokens <= 0:
            return False
        size = self.approx_chars()
        budget_chars = budget * (self._sent_chars or size) / last_prompt_tokens
        if size <= budget_chars:
            return False
        seen = self._seen_count()
        count = len(self._messages)
        old_end = max(PROTECTED_HEAD, min(count - COMPACT_KEEP_LAST, seen))
        tail_end = max(old_end, count - TAIL_KEEP_LAST)
        old = self._messages[PROTECTED_HEAD:old_end]
        tail = self._messages[old_end:tail_end]
        seen_tail = self._messages[old_end:max(old_end, min(tail_end, seen))]

        def plain(message: dict[str, Any]) -> bool:
            return id(message) not in self._readings and _shorten_content(message)

        def reading(message: dict[str, Any]) -> bool:
            return id(message) in self._readings and _shorten_reading(message)

        changed = self._shrink(
            old, (_drop_reasoning, _elide_tool_result, plain, _shorten_arguments, reading), 0.6 * budget_chars)
        changed |= self._shrink(
            tail, (_drop_reasoning, _clip_tool_result, plain, _shorten_arguments, reading), budget_chars)
        changed |= self._shrink(seen_tail, (_elide_tool_result,), budget_chars)
        changed |= self._shrink(old + tail, (_shorten_content,), budget_chars)     # only the readings are left
        return changed

    def _shrink(self, messages: list[dict[str, Any]], steps: Iterable[Callable[[dict], bool]], target: float) -> bool:
        """Apply the steps in turn, each oldest message first, until the whole history is at or below `target` chars."""
        size = self.approx_chars()
        changed = False
        for step in steps:
            for message in messages:
                if size <= target:
                    return changed
                before = _message_chars(message)
                if step(message):
                    changed = True
                    size += _message_chars(message) - before
        return changed

    def emergency_compact(self) -> None:
        """Shrink all but the last messages, after the gateway rejected a request. Results in that request were
        not read by the model, so they are clipped at most, and their images stay."""
        seen = self._seen_count()
        for index in range(PROTECTED_HEAD, len(self._messages) - EMERGENCY_KEEP_LAST):
            message = self._messages[index]
            _drop_reasoning(message)
            if index < seen:
                _elide_tool_result(message)
            else:
                _clip_tool_result(message)
            _shorten_content(message)
            _shorten_content(message, "user")
            _shorten_arguments(message)
        parts = self._image_parts()
        screenshots = {id(part) for part in self._image_parts(screen=True)}
        for part in parts[:max(0, len(parts) - max(1, len(self._image_parts(seen))))]:
            _replace_image(part, SCREENSHOT_DROPPED if id(part) in screenshots else self._image_dropped())

    def drop_newest_image(self) -> bool:
        """Replace the most recent image, for when the gateway keeps rejecting the request; False if there is none."""
        parts = self._image_parts()
        if parts:
            _replace_image(parts[-1], IMAGE_REJECTED)
        return bool(parts)

    def strip_reasoning(self) -> None:
        for message in self._messages:
            _drop_reasoning(message)

    def _image_dropped(self) -> str:
        """Placeholder for a `view_image` picture taken out of the context."""
        try:
            noted = self._image_notes_exist is not None and self._image_notes_exist()
        except Exception:
            noted = False
        return IMAGE_DROPPED_NOTED if noted else IMAGE_DROPPED

    def _seen_count(self) -> int:
        """How many messages the model has read: all that came before its latest reply."""
        for index in range(len(self._messages) - 1, -1, -1):
            if self._messages[index]["role"] == "assistant":
                return index
        return 0

    @staticmethod
    def _drop_oldest(parts: list[dict[str, Any]], keep: int, placeholder: str) -> None:
        for part in parts[:max(0, len(parts) - max(0, keep))]:
            _replace_image(part, placeholder)

    def _image_parts(self, start: int = 0, *, screen: bool | None = None) -> list[dict[str, Any]]:
        """Image parts from message `start` on; `screen` picks only those of the `screen` tool, or only the others."""
        return [part for index, message in enumerate(self._messages)
                if index >= start and isinstance(message.get("content"), list)
                and (screen is None or screen == (index in self._screen_results))
                for part in message["content"] if _is_image(part)]

    def _close_pending(self) -> None:
        for call_id in self._pending:
            self._messages.append({"role": "tool", "tool_call_id": call_id, "content": NOT_EXECUTED})
        self._pending = []

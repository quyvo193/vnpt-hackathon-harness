"""Side call that transcribes one image to text.

The main context keeps only a few images, so what an image said is lost once it is dropped. One small request
(instructions + image, no task history) turns it into text that stays, and gives the main model a second,
independent reading to compare with its own. The gateway quota is shared with the main steps, so the reader
is frugal: one call per distinct image, no retries of its own, nothing late in the task, and it never raises.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
from typing import Any

MODELS_ENV = "VNPTAI_MODELS"        # same variable agent.py resolves the main model from
_DEADLINE_MARGIN_SEC = 20.0         # the side call ends at least this long before the task's own deadline

_DEFAULTS: dict[str, Any] = {
    "transcribe_model": "",                 # "" = settings.model; a full name or the end of one (`v-swift`)
    "transcribe_max_tokens": 2000,
    "transcribe_effort": "low",
    "transcribe_timeout_sec": 30.0,
    "transcribe_min_time_left_sec": 150.0,
}

TRANSCRIBE_PROMPT = """\
Bạn chép lại chữ trong một ảnh tài liệu văn phòng (hóa đơn, đơn đặt hàng, phiếu viết tay, văn bản scan, ảnh màn hình). Người dùng bản chép không còn ảnh để xem lại và sẽ đối chiếu từng ký tự với dữ liệu khác, nên một chỗ đoán trông như đọc được gây hại hơn một chỗ ghi rõ là không chắc.

## Chép gì
- Chép nguyên văn TOÀN BỘ chữ nhìn thấy, từ trên xuống dưới, mỗi dòng trong ảnh một dòng. Không tóm tắt, không sửa lỗi, không điền phần bị mờ, bị che hay bị cắt theo điều bạn cho là hợp lý.
- Mã, mã số thuế, số chứng từ, số tài khoản, ngày tháng, số tiền: chép từng ký tự, giữ nguyên số 0 đứng đầu, dấu tiếng Việt, dấu chấm, dấu phẩy phân cách và đơn vị đúng như trong ảnh.
- Bảng: mỗi hàng một dòng, các ô cách nhau bằng ` | `, hàng tiêu đề trước; ô trống vẫn giữ là ô trống.
- Số tiền vừa ghi bằng số vừa ghi bằng chữ: chép cả hai đúng như viết, kể cả khi chúng không khớp nhau; không tự làm cho khớp.

## Chỗ không chắc
Không đoán. Đánh dấu ngay tại chỗ:
- ký tự không đọc chắc: `[?]` thay cho từng ký tự đó, ví dụ `HD-00[?]71`;
- chữ số có thể là một trong hai: ghi cả hai, ví dụ `[3?8]`;
- cả một trường không đọc được: `[không đọc được]`.

## Chỗ không phải chữ in thường
Ghi nhãn trong ngoặc ngay sau nội dung:
- chữ viết tay: `(viết tay)`;
- chữ bị gạch: `(bị gạch)`; giá trị in có giá trị viết tay sửa bên cạnh thì chép cả hai, ví dụ `12 (bị gạch) 15 (viết tay)`;
- con dấu: `(dấu: chữ đọc được trên dấu)`; chữ ký: `(chữ ký)`;
- ô đánh dấu: `[x]` nếu có dấu tích hoặc gạch chéo, `[ ]` nếu để trống.

## Cách trả lời
Chỉ xuất bản chép: không lời dẫn, không giải thích, không nhận xét, không tính toán, không kết luận về công việc. Sau bản chép thêm đúng một dòng cuối:
`Độ chắc: cao|vừa|thấp - vài chữ nêu trường nào còn nghi ngờ`
"""

USER_TEMPLATE = "Nguồn ảnh (chỉ để tham chiếu, không chép vào kết quả): {label}\nChép lại toàn bộ chữ trong ảnh này."

CUT_NOTICE = ("[Bản chép bị cắt vì quá dài: phần dưới của ảnh CHƯA được chép. "
              "Xem phần còn lại bằng `crop` từng vùng nhỏ hơn.]")


def resolve_model(wanted: str | None, main_model: str | None, models_env: str | None) -> str:
    """Gateway name for the side call: the main model when nothing is asked for.

    Mirrors `select_model` in agent.py: a full name, or the end of one of the names in VNPTAI_MODELS (`v-swift`).
    When the variable does not list it, a bare suffix borrows the main model's prefix, since the gateway
    rejects a name without one.
    """
    main = (main_model or "").strip()
    wanted = (wanted or "").strip()
    if not wanted:
        return main
    names = [name.strip() for name in (models_env or "").split(",") if name.strip()]
    if wanted in names:
        return wanted
    for name in names:
        if name.endswith(wanted):
            return name
    if "/" not in wanted and "/" in main:
        return f"{main.rsplit('/', 1)[0]}/{wanted}"
    return wanted


class Reader:
    """Transcribes images through `llm`, once per distinct image; `read` returns None instead of failing."""

    def __init__(self, llm, settings):
        self._llm = llm
        self._settings = settings
        self._done: dict[str, str] = {}                     # sha256 of the data URL -> transcript
        self._pending: dict[str, asyncio.Future] = {}       # calls in flight, shared by concurrent readers
        self.calls = 0              # requests started
        self.cache_hits = 0         # answered from a finished or in-flight call
        self.failures = 0           # error, timeout or empty answer
        self.skipped_late = 0       # not attempted: too little time left
        self.last_call: dict[str, Any] = {}     # gateway stats of the latest side call (kept off llm.last_call)

    def _setting(self, name: str):
        return getattr(self._settings, name, _DEFAULTS[name])

    @property
    def model(self) -> str:
        return resolve_model(self._setting("transcribe_model"), getattr(self._settings, "model", ""),
                             os.environ.get(MODELS_ENV))

    def stats(self) -> dict[str, int]:
        return {"calls": self.calls, "cache_hits": self.cache_hits, "failures": self.failures,
                "skipped_late": self.skipped_late}

    async def read(self, data_url: str, *, label: str, time_left: float) -> str | None:
        key = hashlib.sha256(data_url.encode("utf-8", "surrogatepass")).hexdigest()
        if key in self._done:
            self.cache_hits += 1
            return self._done[key]
        pending = self._pending.get(key)
        if pending is not None:
            self.cache_hits += 1
            # Shielded: a cancelled follower must not cancel the future the owner and other followers use.
            return await asyncio.shield(pending)

        # Late in the task the shared quota belongs to the main model.
        budget = min(float(self._setting("transcribe_timeout_sec")), time_left - _DEADLINE_MARGIN_SEC)
        if time_left < float(self._setting("transcribe_min_time_left_sec")) or not budget > 0:
            self.skipped_late += 1
            return None

        future = self._pending[key] = asyncio.get_running_loop().create_future()
        text = None
        try:
            text = await self._call(data_url, label, budget)
            if text is None:
                self.failures += 1      # not cached: a later view of the same image may try again
            else:
                self._done[key] = text
            return text
        finally:    # every exit, cancellation included: followers get None rather than wait forever
            del self._pending[key]
            if not future.done():
                future.set_result(text)

    async def _call(self, data_url: str, label: str, budget: float) -> str | None:
        llm = self._llm
        messages = [
            {"role": "system", "content": TRANSCRIBE_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": USER_TEMPLATE.format(label=label)},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]},
        ]
        self.calls += 1
        # chat() replaces llm.last_call, which the control loop reads as the stats of its own main step.
        had_stats = hasattr(llm, "last_call")
        main_stats = getattr(llm, "last_call", None)
        try:
            # time_left stops chat()'s own retries; wait_for also bounds its time in the limiter queue.
            response = await asyncio.wait_for(
                llm.chat(messages, model=self.model or None, reasoning_effort=self._setting("transcribe_effort"),
                         max_tokens=int(self._setting("transcribe_max_tokens")), time_left=budget),
                budget)
        except Exception:       # CancelledError is a BaseException and propagates
            return None
        finally:
            if had_stats:
                if llm.last_call is not main_stats:
                    self.last_call = llm.last_call
                llm.last_call = main_stats

        # Reasoning is the model thinking about the page, not a transcription: an empty answer is a failure.
        content = getattr(response, "content", None)
        text = content.strip() if isinstance(content, str) else ""
        if not text:
            return None
        if getattr(response, "finish_reason", None) == "length":
            text = f"{text}\n{CUT_NOTICE}"
        return text

"""The control loop: one model call per step, its tool calls executed in order, until the model finishes or time is up.

Pure orchestration: the model client, toolbox, history and trajectory are passed in (see the interfaces in
`llm.py`, `tools.py`, `history.py`, `trajectory.py`), time comes from an injected clock. Whatever happens, the loop
ends with exactly one `trajectory.finish(...)`; the only things it lets out are a cancellation and a gateway error
that the Round 1 runner is meant to see (`Settings.raise_infra_errors`): the gateway was still failing when the
loop ended, it had not answered for `Settings.raise_infra_min_outage_sec` (or ever), `finish` was never accepted and
/app/output is empty. With any output present, or after a shorter outage, the loop returns normally, because a trial
that ends in an exception scores nothing. Our own deadline cutting a healthy model call is never such an error.
"""
from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from . import prompts
from .contracts import INFRA_ERROR_NAMES, LLMRequestError, LLMResponse, Settings, ToolCall, ToolResult

MAX_NO_TOOL_RESPONSES = 3     # answers without a tool call in a row before giving up ...
MAX_NO_TOOL_RESPONSES_EMPTY = 8   # ... and while /app/output is still empty
MAX_FINISH_REFUSALS = 1       # times `finish` is refused because /app/output is empty
MAX_REQUEST_REJECTIONS = 6    # rejected requests in a row before giving up
REQUEST_BACKOFF_SEC = (2.0, 4.0, 8.0, 15.0)    # waits between them: a rejection can be a passing gateway fault
ACCESS_STATUSES = (401, 403, 404)   # key, policy or model refused: nothing in the request to repair
ACCESS_BACKOFF_SEC = (5.0, 10.0, 20.0, 30.0, 30.0, 30.0, 30.0)   # a gateway fault can look like this for minutes
MAX_ACCESS_REJECTIONS = len(ACCESS_BACKOFF_SEC) + 1              # give up once the whole schedule has been waited out
MAX_STEP_ERRORS = 5           # unexpected exceptions in a row
LOW_EFFORT = "low"
DEADLINE_ERROR_NAME = "DeadlineExceeded"   # llm.chat gave up because the task's time ran out, not the gateway
GATEWAY_BACKOFF_SEC = (5.0, 10.0, 20.0)    # waits after gateway failures in a row
LAST_REPLY_WINDOW_SEC = 60.0  # a reply this close to deadline_sec is the last one: its tools get tool_deadline_sec
NEXT_CALL_RESERVE_SEC = 40.0  # tools of an earlier reply stop this long before deadline_sec: one more model call
#                               (so such a reply has at least 60 - 40 = 20 s for its tools)
OUTPUT_GATE_TOOLS = ("view_image",)   # refused while the output gate is closed: it only looks (`screen` also acts)
WRITING_TOOLS = ("write_file", "run_shell")   # after one of these in a reply the gate looks at /app/output again

_Outcome = tuple[str, "str | None", "BaseException | None"]   # status, summary, exception to re-raise


@dataclass
class LoopResult:
    status: str               # "finished" | "deadline" | "max_steps" | "error"
    steps: int                # model responses received
    summary: str | None


async def run_loop(*, llm, toolbox, history, trajectory, settings: Settings, tool_specs: list[dict],
                   clock: Callable[[], float] = time.monotonic, started_at: float | None = None,
                   sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep) -> LoopResult:
    """Drive the model until it finishes, the deadline passes, the step limit is hit or it cannot go on.

    `started_at` is the clock value when the task started (defaults to now): time limits count from there.
    `sleep` waits out gateway failures.
    """
    run = _Run(llm, toolbox, history, trajectory, settings, tool_specs, clock,
               clock() if started_at is None else started_at, sleep)
    try:
        status, summary, reraise = await run.drive()
        if status != "finished" and run.gateway_error is not None:
            reraise = await run.gateway_error_to_raise()
            if reraise is not None:
                status = "error"
    except Exception as exc:  # the loop must never crash a task
        run.event("loop_error", _describe(exc))
        status, summary, reraise = "error", None, None
    except BaseException:     # asyncio.CancelledError: Harbor's kill at the task timeout
        trajectory.finish("cancelled", summary=None, usage=run.usage())
        raise
    trajectory.finish(status, summary=summary, usage=run.usage())
    if reraise is not None:
        raise reraise
    return LoopResult(status=status, steps=run.steps, summary=summary)


def _describe(exc: BaseException, limit: int = 500) -> str:
    return f"{type(exc).__name__}: {exc}"[:limit]


class _Run:
    def __init__(self, llm, toolbox, history, trajectory, settings: Settings, tool_specs: list[dict],
                 clock: Callable[[], float], started_at: float, sleep: Callable[[float], Awaitable[Any]]):
        self.llm, self.toolbox, self.history, self.trajectory = llm, toolbox, history, trajectory
        self.settings, self.tool_specs, self.clock, self.started_at = settings, tool_specs, clock, started_at
        self.sleep = sleep
        self.steps = 0
        self.wrapped_up = False
        self.progress_nudged = False
        self.gate = "waiting"             # output gate: "waiting" | "closed" (looking is refused) | "open" (for good)
        self.gate_refusals = 0
        self.gate_listed_at = 0           # value of `steps` at the gate's latest listing: one per model reply
        self.wrote_in_reply = False       # a call in WRITING_TOOLS ran in the current reply ...
        self.gate_relisted = False        # ... and the gate has looked again since
        self.no_tool_streak = 0
        self.finish_refusals = 0
        self.reviewed = False
        self.request_errors = 0           # rejected requests in a row
        self.access_errors = 0            # requests refused with one of ACCESS_STATUSES in a row
        self.step_errors = 0              # unexpected exceptions in a row
        self.length_retry_used = False    # the previous answer was empty with finish_reason "length"
        self.next_tool_choice: str | None = None   # overrides for the next model call only
        self.next_effort: str | None = None
        self.nudge_pending = False        # our nudge is the last message of the history
        self.gateway_error: BaseException | None = None   # latest gateway failure with no model reply since
        self.gateway_failures = 0         # such failures in a row
        self.last_reply_at: float | None = None    # elapsed time when the latest model reply arrived
        self.fallback_noted = False       # the client's switch to the fallback model is in the trajectory
        self.fallback_refusal_noted = False
        self.tools_until = settings.tool_deadline_sec   # elapsed time by which the tools of the current reply must end

    # ------------------------------------------------------------ small helpers

    def elapsed(self) -> float:
        return self.clock() - self.started_at

    def time_left(self) -> float:
        """Until no new model call may start."""
        return self.settings.deadline_sec - self.elapsed()

    def tool_time_left(self) -> float:
        """What is left of the time the tools of the current reply share (see `reply_arrived`)."""
        return self.tools_until - self.elapsed()

    def reply_arrived(self) -> None:
        """Note when the model answered and fix the time by which the tools it asked for must be done.

        The last reply may use the time up to `tool_deadline_sec`. Any earlier one has to leave room for one more
        model call, or a single hanging command would end the task without a chance to write the result down.
        """
        now = self.last_reply_at = self.elapsed()
        deadline = self.settings.deadline_sec
        self.tools_until = self.settings.tool_deadline_sec
        if now < deadline - LAST_REPLY_WINDOW_SEC:
            self.tools_until = min(self.tools_until, deadline - NEXT_CALL_RESERVE_SEC)

    def event(self, kind: str, detail: Any = None) -> None:
        self.trajectory.add_event(kind, detail, elapsed_sec=self.elapsed())

    def usage(self) -> dict[str, Any]:
        return {"prompt_tokens": getattr(self.llm, "total_prompt_tokens", 0),
                "completion_tokens": getattr(self.llm, "total_completion_tokens", 0),
                "n_calls": getattr(self.llm, "n_calls", 0),
                "rate_limit_hits": getattr(self.llm, "rate_limit_hits", 0) or 0,
                "wait_sec": round(float(getattr(self.llm, "wait_sec", 0.0) or 0.0), 1),
                "retries": getattr(self.llm, "retries", 0) or 0}

    def call_stats(self) -> dict[str, Any] | None:
        """What the client recorded about its latest call: attempts, waits, 429s."""
        stats = getattr(self.llm, "last_call", None)
        if not isinstance(stats, dict) or not stats:
            return None
        return {name: round(value, 1) if isinstance(value, float) else value for name, value in stats.items()}

    def step_note(self, note: str | None = None) -> str | None:
        stats = self.call_stats()
        gateway = "gateway: " + ", ".join(f"{name}={value}" for name, value in stats.items()) if stats else None
        return "; ".join(part for part in (note, gateway) if part) or None

    async def output_listing(self) -> str | None:
        """Listing of /app/output; "" when empty, None when it could not be read."""
        try:
            return (await self.toolbox.output_dir_listing() or "").strip()
        except Exception as exc:
            self.event("listing_error", _describe(exc))
            return None

    # ------------------------------------------------------------ the loop

    async def drive(self) -> _Outcome:
        while True:
            if self.elapsed() >= self.settings.deadline_sec:
                return "deadline", None, None
            if self.steps >= self.settings.max_steps:
                return "max_steps", None, None
            try:
                outcome = await self.step()
            except Exception as exc:
                self.step_errors += 1
                self.event("step_error", _describe(exc))
                if self.step_errors >= MAX_STEP_ERRORS:
                    return "error", None, None
                continue
            if outcome is not None:
                return outcome

    async def step(self) -> _Outcome | None:
        """One model call and everything it asks for. Returns the outcome when the loop has to stop."""
        await self.check_output_gate()
        self.announce_progress()
        self.announce_wrap_up()
        options: dict[str, Any] = {"tools": self.tool_specs, "time_left": self.time_left()}
        if self.next_tool_choice is not None:
            options["tool_choice"] = self.next_tool_choice
        if self.next_effort is not None:
            options["reasoning_effort"] = self.next_effort
        try:
            try:
                response: LLMResponse = await self.llm.chat(self.history.messages(), **options)
            finally:    # the switch happens inside a call, which may still fail or be cancelled
                self.note_model_fallback()
        except LLMRequestError as exc:
            return await self.on_rejected_request(exc)
        except Exception as exc:
            if type(exc).__name__ == DEADLINE_ERROR_NAME:
                return self.on_deadline_in_call(exc)
            if type(exc).__name__ in INFRA_ERROR_NAMES:
                return await self.on_gateway_failure(exc)
            raise
        self.steps += 1
        self.reply_arrived()
        self.request_errors = self.access_errors = 0
        self.gateway_error, self.gateway_failures = None, 0
        self.next_tool_choice = self.next_effort = None
        # What it says and what it thought: with pictures just shown, the reading is in one or the other.
        said = "\n".join(part.strip() for part in (response.content, response.reasoning)
                         if isinstance(part, str) and part.strip())
        await self.tell_toolbox("observe_reply", step=self.steps, text=said or None, time_left=self.tool_time_left())
        if response.tool_calls:
            outcome = await self.run_tool_calls(response)
        else:
            outcome = await self.on_no_tool_call(response, had_tool_choice=options.get("tool_choice"))
        self.step_errors = 0
        return outcome

    def note_model_fallback(self) -> None:
        """Record once that the client gave up on the main model (`Settings.fallback_model`). Nothing else changes
        here: a reply from the fallback model is a reply, and a fallback that fails is a gateway failure like any."""
        refused = getattr(self.llm, "fallback_refused", None)
        if isinstance(refused, dict) and not self.fallback_refusal_noted:
            # The client is back on the main model for good, as if there were no fallback.
            self.fallback_refusal_noted = True
            self.event("model_fallback_refused", dict(refused))
        if self.fallback_noted or getattr(self.llm, "fallback_used", False) is not True:
            return
        self.fallback_noted = True

        def rounded(name: str) -> float | None:
            value = getattr(self.llm, name, None)
            return round(value, 1) if isinstance(value, (int, float)) else None

        self.event("model_fallback", {
            "from": getattr(self.llm, "fallback_from", None), "to": getattr(self.llm, "fallback_to", None),
            "elapsed_sec": rounded("fallback_at_sec"), "rate_limited_sec": rounded("fallback_after_sec")})

    async def check_output_gate(self) -> None:
        """From `output_gate_sec` on, a task that owes files in /app/output and has none stops looking and writes.

        One listing per model reply (none before the first, none for a model call that is only being retried) until
        a file is there; then the gate is open for good. While it is closed the calls in OUTPUT_GATE_TOOLS are
        refused (see `execute`); the model is told once, here, unless the wrap-up message of this same turn already
        says it. An unreadable listing changes nothing.
        """
        at = getattr(self.settings, "output_gate_sec", 0)
        if not at or not self.settings.require_output_on_finish or self.gate == "open" or self.elapsed() < at:
            return
        if self.gate_listed_at == self.steps:
            return
        self.gate_listed_at = self.steps
        listing = await self.output_listing()
        if listing is None:
            return
        if listing:
            self.open_output_gate()
            return
        if self.gate == "closed":
            return
        self.gate = "closed"
        left = max(0, int(self.time_left()))
        announced = not self.wrapped_up and self.elapsed() < self.settings.wrap_up_sec
        if announced:
            self.history.add_user(prompts.OUTPUT_GATE.format(minutes=round(self.elapsed() / 60), seconds=left))
            self.progress_nudged = True   # it would say the same thing in the same turn, or a weaker one later
        self.event("output_gate", {"seconds_left": left, "announced": announced})

    def open_output_gate(self) -> None:
        if self.gate == "closed":
            self.event("output_gate_lifted", {"refusals": self.gate_refusals})
        self.gate = "open"

    async def output_gate_refuses(self, call: ToolCall) -> bool:
        """Whether the closed gate refuses this call. After a call of the same reply that may have written the
        output, /app/output is listed once more first: `[write_file, view_image]` must not be told it is empty."""
        if self.gate != "closed" or call.name not in OUTPUT_GATE_TOOLS:
            return False
        if self.wrote_in_reply and not self.gate_relisted:
            self.gate_relisted = True
            if await self.output_listing():
                self.open_output_gate()
                return False
        self.gate_refusals += 1
        self.event("output_gate_refused", {"tool": call.name, "count": self.gate_refusals})
        return True

    def announce_progress(self) -> None:
        at = getattr(self.settings, "progress_nudge_sec", 0)
        if not at or self.progress_nudged or self.elapsed() < at:
            return
        if self.wrapped_up or self.elapsed() >= self.settings.wrap_up_sec:   # the wrap-up of this turn says it
            return
        self.progress_nudged = True
        left = max(0, int(self.time_left()))
        self.history.add_user(prompts.PROGRESS_NUDGE.format(minutes=round(self.elapsed() / 60), seconds=left))
        self.event("progress_nudge", {"seconds_left": left})

    def announce_wrap_up(self) -> None:
        if self.wrapped_up or self.elapsed() < self.settings.wrap_up_sec:
            return
        self.wrapped_up = True
        seconds = max(0, int(self.time_left()))
        self.history.add_user(prompts.WRAP_UP.format(seconds=seconds))
        self.event("wrap_up", {"seconds_left": seconds})

    # ------------------------------------------------------------ tool calls and finish

    async def run_tool_calls(self, response: LLMResponse) -> _Outcome | None:
        self.no_tool_streak = 0
        self.length_retry_used = False
        results: list[tuple[ToolCall, ToolResult]] = []
        outcome: _Outcome | None = None
        alone = len(response.tool_calls) == 1
        try:
            self.history.add_assistant(response.message)
            self.nudge_pending = False
            # With the gate closed nothing is handed over to be started early: those calls will be refused.
            await self.tell_toolbox("begin_reply", calls=[] if self.gate == "closed" else list(response.tool_calls),
                                    time_left=self.tool_time_left())
            self.wrote_in_reply = self.gate_relisted = False
            for call in response.tool_calls:      # the gateway wants one tool message per tool_call_id
                result = await self.execute(call)
                self.wrote_in_reply |= call.name in WRITING_TOOLS
                if result.is_finish and not alone:
                    # The model has not seen the results of the calls it sent along: no finish on blind faith.
                    self.event("finish_not_alone", {"calls": len(response.tool_calls)})
                    result = ToolResult(text=prompts.FINISH_NOT_ALONE)
                elif result.is_finish:
                    objection = await self.objection_to_finish()
                    if objection is None:
                        outcome = ("finished", result.finish_summary, None)
                    else:
                        result = ToolResult(text=objection)
                results.append((call, result))
                try:
                    self.history.add_tool_result(call, result)
                except Exception as exc:  # must not cost the other calls their answers, or an accepted finish
                    self.event("history_error", {"tool_call_id": call.id, "error": _describe(exc)})
        finally:  # also on cancellation: the response and what was done for it belong in the trajectory
            self.trajectory.add_step(response=response, tool_results=results, elapsed_sec=self.elapsed(),
                                     note=self.step_note())
        if outcome is None and self.history.compact(response.prompt_tokens):
            self.event("compact", {"prompt_tokens": response.prompt_tokens})
        return outcome

    async def tell_toolbox(self, hook: str, **details: Any) -> None:
        """Call an optional hook of the toolbox, which may lack it and may not fail the step:
        `observe_reply` (every reply: its text is the model's reading of the images it was just shown) and
        `begin_reply` (the tool calls of a reply start: per-reply limits, calls it may begin early)."""
        method = getattr(self.toolbox, hook, None)
        if not callable(method):
            return
        try:
            pending = method(**details)
            if inspect.isawaitable(pending):
                await pending
        except Exception as exc:
            self.event("tool_error", {"tool": hook, "error": _describe(exc)})

    async def execute(self, call: ToolCall) -> ToolResult:
        if await self.output_gate_refuses(call):
            return ToolResult(text=prompts.OUTPUT_GATE_REFUSAL)
        try:
            return await self.toolbox.execute(call, time_left=self.tool_time_left())
        except Exception as exc:  # the toolbox promises not to raise; a missing tool message would break the chat
            self.event("tool_error", {"tool": call.name, "error": _describe(exc)})
            return ToolResult(text=prompts.TOOL_FAILED.format(error=_describe(exc, 300)))

    async def objection_to_finish(self) -> str | None:
        """None when `finish` is accepted, else the text to answer the call with."""
        if self.settings.require_output_on_finish and self.finish_refusals < MAX_FINISH_REFUSALS:
            if await self.output_listing() == "":
                self.finish_refusals += 1
                self.event("finish_refused", {"reason": "output directory is empty", "count": self.finish_refusals})
                return prompts.EMPTY_OUTPUT_REFUSAL
        if self.settings.finish_review and not self.reviewed and not self.wrapped_up:
            self.reviewed = True
            self.event("finish_review")
            return prompts.REVIEW_CHECKLIST
        return None

    # ------------------------------------------------------------ answers without a tool call

    async def on_no_tool_call(self, response: LLMResponse, *, had_tool_choice: str | None) -> _Outcome | None:
        empty = not (response.content or "").strip()
        out_of_tokens = empty and response.finish_reason == "length"   # reasoning used up max_tokens
        if out_of_tokens and not self.length_retry_used:
            self.length_retry_used = True
            self.next_effort = LOW_EFFORT
            self.next_tool_choice = had_tool_choice
            self.trajectory.add_step(
                response=response, elapsed_sec=self.elapsed(),
                note=self.step_note("empty answer with finish_reason=length; retrying with low reasoning effort"))
            return None
        self.length_retry_used = out_of_tokens
        self.no_tool_streak += 1
        if not empty:
            self.history.add_assistant(response.message)
            self.nudge_pending = False
        self.trajectory.add_step(response=response, elapsed_sec=self.elapsed(), note=self.step_note("no tool call"))
        if self.no_tool_streak >= MAX_NO_TOOL_RESPONSES and (
                # with nothing in /app/output yet, stopping here would leave the task without any answer
                self.no_tool_streak >= MAX_NO_TOOL_RESPONSES_EMPTY or await self.output_listing() != ""):
            self.event("no_tool_calls_stop", {"count": self.no_tool_streak})
            return "finished", (response.content or None), None
        if not self.nudge_pending:    # an empty answer is not kept, so the previous nudge still ends the history
            self.history.add_user(prompts.NUDGE_NO_TOOL_CALL)
            self.nudge_pending = True
        self.next_tool_choice = "required"
        if out_of_tokens:
            self.next_effort = LOW_EFFORT
        return None

    # ------------------------------------------------------------ failed model calls

    async def on_rejected_request(self, exc: LLMRequestError) -> _Outcome | None:
        status = getattr(exc, "status", None)
        access = status in ACCESS_STATUSES
        if access:
            self.access_errors += 1
            count, limit, backoff = self.access_errors, MAX_ACCESS_REJECTIONS, ACCESS_BACKOFF_SEC
        else:
            self.request_errors += 1
            count, limit, backoff = self.request_errors, MAX_REQUEST_REJECTIONS, REQUEST_BACKOFF_SEC
        delay = None if count >= limit else self.wait_for(backoff, count - 1)
        self.event("llm_request_error", {
            "error": _describe(exc), "status": status, "count": count, "retry_in_sec": delay,
            "context_overflow": bool(getattr(exc, "context_overflow", False))})
        if delay is None:
            return "error", None, None
        if access:    # the same request again, later: it was not what the gateway objected to
            await self.sleep(delay)
            return None
        self.history.emergency_compact()
        if self.request_errors >= 2:
            # Still rejected: take out whatever of ours the gateway may be objecting to, whatever it called it.
            self.next_tool_choice = self.next_effort = None
        if self.request_errors == 2:
            for name in ("drop_newest_image", "strip_reasoning"):
                method = getattr(self.history, name, None)
                if callable(method) and method() and name == "drop_newest_image":
                    await self.tell_toolbox("forget_newest_image")   # the model never saw it: no note for it
        await self.sleep(delay)
        return None

    def wait_for(self, backoff: tuple[float, ...], failures_before: int) -> float:
        """Seconds to wait after one more failure, never past the deadline for model calls."""
        return min(backoff[min(failures_before, len(backoff) - 1)], max(0.0, self.time_left()))

    def on_deadline_in_call(self, exc: Exception) -> _Outcome:
        """llm.chat gave up because the task's time ran out. It says what the gateway was doing until then."""
        cause = getattr(exc, "gateway_error", None)
        if not (isinstance(cause, Exception) and type(cause).__name__ in INFRA_ERROR_NAMES):
            cause = None    # a healthy request was clipped: the task is simply out of time
        self.gateway_error = cause
        self.event("deadline_in_model_call", {"error": _describe(exc), "gateway": self.call_stats(),
                                              "gateway_error": _describe(cause) if cause else None})
        return "deadline", None, None

    async def on_gateway_failure(self, exc: Exception) -> _Outcome | None:
        # Also in the last seconds: a healthy request that our deadline clipped arrives as DeadlineExceeded.
        delay = self.wait_for(GATEWAY_BACKOFF_SEC, self.gateway_failures)
        self.gateway_error = exc
        self.gateway_failures += 1
        self.event("infra_error", {"error": _describe(exc), "retry_in_sec": delay, "gateway": self.call_stats()})
        await self.sleep(delay)
        return None

    async def gateway_error_to_raise(self) -> BaseException | None:
        """The loop ended without an accepted finish while the gateway was failing: hand that to the runner?

        Only when nothing was produced and the gateway has been away for long, or never answered. A trial that ends
        in an exception scores nothing, so drafted work is kept, and so is work that leaves nothing in /app/output
        (a task done inside an application): congestion in the last minutes is a task that ran out of time.
        """
        silence = None if self.last_reply_at is None else self.elapsed() - self.last_reply_at
        long_outage = silence is None or silence >= self.settings.raise_infra_min_outage_sec
        raising = bool(self.settings.raise_infra_errors and long_outage
                       and not await self.output_listing())   # "" or unreadable
        self.event("gateway_down_at_end", {
            "error": _describe(self.gateway_error), "raised": raising,
            "no_reply_for_sec": None if silence is None else round(silence, 1)})
        return self.gateway_error if raising else None

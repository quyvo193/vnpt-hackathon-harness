"""Tests of the control loop. Everything around it is faked; time is an injected clock."""
from __future__ import annotations

import asyncio
import dataclasses
import unittest
import unittest.mock

from vharness import prompts
from vharness.contracts import LLMRequestError, LLMResponse, Settings, ToolCall, ToolResult
from vharness.loop import LoopResult, run_loop

TOOL_SPECS = [{"type": "function", "function": {"name": "run_shell"}}]


# ---------------------------------------------------------------- fakes

class FakeClock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class RateLimitError(Exception):
    """Same class name as the gateway error Harbor reruns."""


class APIConnectionError(Exception):
    pass


class ServiceUnavailableError(Exception):
    pass


class DeadlineExceeded(Exception):
    """Same class name as what llm.chat raises when it gave up because the task's time ran out.

    `gateway_error` is what the gateway was failing with until then; None when a healthy request was clipped.
    """

    def __init__(self, message: str = "no time left for the model call", gateway_error: Exception | None = None):
        super().__init__(message)
        self.gateway_error = gateway_error


class Timed:
    """A script item that takes `seconds` of model time instead of the default."""

    def __init__(self, seconds: float, item):
        self.seconds, self.item = seconds, item


def call(call_id: str, name: str = "run_shell", **arguments) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments, raw_arguments="{}")


def finish_call(call_id: str = "fin", summary: str = "xong") -> ToolCall:
    return call(call_id, "finish", summary=summary)


_response_no = 0


def response(*calls: ToolCall, content: str | None = None, finish_reason: str | None = None,
             prompt_tokens: int = 100, completion_tokens: int = 10) -> LLMResponse:
    global _response_no
    _response_no += 1
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": "{}"}} for c in calls]
    return LLMResponse(
        id=f"resp-{_response_no}", model="v-pro", content=content, reasoning=None, tool_calls=list(calls),
        finish_reason=finish_reason or ("tool_calls" if calls else "stop"),
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, message=message)


class FakeLLM:
    def __init__(self, script, *, clock: FakeClock, log: list, seconds_per_call: float = 1.0):
        self.script = list(script)
        self.clock, self.log, self.seconds_per_call = clock, log, seconds_per_call
        self.calls: list[dict] = []
        self.total_prompt_tokens = self.total_completion_tokens = self.n_calls = 0
        self.stats: dict | None = None      # when set, every call leaves it in `last_call` like the real client

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": list(messages), **kwargs})
        self.log.append("llm.chat")
        if not self.script:
            self.clock.advance(self.seconds_per_call)
            raise AssertionError("test script exhausted")
        item = self.script.pop(0)
        seconds = self.seconds_per_call
        if isinstance(item, Timed):
            seconds, item = item.seconds, item.item
        self.clock.advance(seconds)
        if self.stats is not None:
            self.last_call = dict(self.stats, duration_sec=seconds)
        if isinstance(item, BaseException):
            raise item
        self.n_calls += 1
        self.total_prompt_tokens += item.prompt_tokens
        self.total_completion_tokens += item.completion_tokens
        return item


class FakeToolbox:
    def __init__(self, *, clock: FakeClock, log: list, listing="answer.json", seconds_per_call: float = 0.0):
        self.clock, self.log, self.listing, self.seconds_per_call = clock, log, listing, seconds_per_call
        self.executed: list[tuple[ToolCall, float]] = []
        self.listing_calls = 0
        self.raise_on: dict[str, BaseException] = {}
        self.replies: list[dict] = []       # what observe_reply was told
        self.begun: list[dict] = []         # what begin_reply was told

    def observe_reply(self, **details) -> None:
        self.replies.append(details)

    def begin_reply(self, **details) -> None:
        self.begun.append(details)
        self.log.append("toolbox.begin_reply")

    async def execute(self, tool_call: ToolCall, *, time_left: float) -> ToolResult:
        self.executed.append((tool_call, time_left))
        self.log.append(f"toolbox.execute:{tool_call.id}")
        self.clock.advance(self.seconds_per_call)
        if tool_call.id in self.raise_on:
            raise self.raise_on[tool_call.id]
        if tool_call.name == "finish":
            return ToolResult(text="finish", is_finish=True, finish_summary=(tool_call.arguments or {}).get("summary"))
        return ToolResult(text=f"out:{tool_call.id}")

    async def output_dir_listing(self) -> str:
        self.listing_calls += 1
        value = self.listing(self) if callable(self.listing) else self.listing
        if isinstance(value, BaseException):
            raise value
        return value


class FakeHistory:
    def __init__(self, *, log: list):
        self.log = log
        self.items: list[tuple] = [("system",), ("user", "instruction")]
        self.compact_calls: list[int] = []
        self.emergency_compacts = 0
        self.compact_result = False

    def messages(self) -> list:
        return list(self.items)

    def add_assistant(self, message: dict) -> None:
        self.items.append(("assistant", message))
        self.log.append("history.add_assistant")

    def add_tool_result(self, tool_call: ToolCall, result: ToolResult) -> None:
        self.items.append(("tool", tool_call.id, result.text))
        self.log.append(f"history.add_tool_result:{tool_call.id}")

    def add_user(self, text: str) -> None:
        self.items.append(("user", text))
        self.log.append("history.add_user")

    def compact(self, last_prompt_tokens: int) -> bool:
        self.compact_calls.append(last_prompt_tokens)
        self.log.append("history.compact")
        return self.compact_result

    def emergency_compact(self) -> None:
        self.emergency_compacts += 1
        self.log.append("history.emergency_compact")

    def drop_newest_image(self) -> bool:
        self.log.append("history.drop_newest_image")
        return True

    def strip_reasoning(self) -> None:
        self.log.append("history.strip_reasoning")

    # helpers for assertions
    def users(self) -> list[str]:
        return [item[1] for item in self.items[2:] if item[0] == "user"]

    def tools(self) -> list[tuple[str, str]]:
        return [(item[1], item[2]) for item in self.items if item[0] == "tool"]

    def assistants(self) -> list[dict]:
        return [item[1] for item in self.items if item[0] == "assistant"]


class FakeTrajectory:
    def __init__(self, *, log: list):
        self.log = log
        self.steps: list[dict] = []
        self.events: list[tuple] = []
        self.finishes: list[dict] = []

    def add_step(self, *, response, tool_results=(), elapsed_sec, note=None) -> None:
        self.steps.append({"response": response, "tool_results": list(tool_results),
                           "elapsed_sec": elapsed_sec, "note": note})
        self.log.append("trajectory.add_step")

    def add_event(self, kind, detail=None, *, elapsed_sec=None) -> None:
        self.events.append((kind, detail))

    def finish(self, status, *, summary=None, usage=None) -> None:
        self.finishes.append({"status": status, "summary": summary, "usage": usage})

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events]


class LoopCase(unittest.IsolatedAsyncioTestCase):
    def build(self, script, *, settings: Settings | None = None, listing="answer.json",
              llm_seconds: float = 1.0, tool_seconds: float = 0.0):
        self.clock = FakeClock()
        self.log: list[str] = []
        self.settings = settings or Settings()
        self.llm = FakeLLM(script, clock=self.clock, log=self.log, seconds_per_call=llm_seconds)
        self.toolbox = FakeToolbox(clock=self.clock, log=self.log, listing=listing, seconds_per_call=tool_seconds)
        self.history = FakeHistory(log=self.log)
        self.trajectory = FakeTrajectory(log=self.log)
        self.sleeps: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.clock.advance(seconds)

    async def run_it(self) -> LoopResult:
        return await run_loop(llm=self.llm, toolbox=self.toolbox, history=self.history,
                              trajectory=self.trajectory, settings=self.settings, tool_specs=TOOL_SPECS,
                              clock=self.clock, started_at=self.clock.now, sleep=self.sleep)

    def assert_finished_once(self, status: str) -> dict:
        self.assertEqual(len(self.trajectory.finishes), 1, self.trajectory.finishes)
        self.assertEqual(self.trajectory.finishes[0]["status"], status)
        return self.trajectory.finishes[0]


# ---------------------------------------------------------------- 1, 2: steps and tool calls

class NormalStepTests(LoopCase):
    async def test_one_step_then_finish_in_the_documented_order(self):
        first = response(call("c1"), prompt_tokens=1234)
        self.build([first, response(finish_call(summary="đã ghi answer.json"))])

        result = await self.run_it()

        self.assertEqual(result, LoopResult(status="finished", steps=2, summary="đã ghi answer.json"))
        self.assertEqual(self.log[:7], ["llm.chat", "history.add_assistant", "toolbox.begin_reply",
                                        "toolbox.execute:c1", "history.add_tool_result:c1", "trajectory.add_step",
                                        "history.compact"])
        self.assertEqual(self.history.compact_calls, [1234])
        self.assertIs(self.history.assistants()[0], first.message)
        self.assertEqual(self.trajectory.steps[0]["response"], first)
        self.assertEqual([c.id for c, _ in self.trajectory.steps[0]["tool_results"]], ["c1"])
        finish = self.assert_finished_once("finished")
        self.assertEqual(finish["summary"], "đã ghi answer.json")

    async def test_chat_gets_messages_tools_and_no_overrides(self):
        self.build([response(finish_call())])
        await self.run_it()
        sent = self.llm.calls[0]
        self.assertEqual(sent["messages"], [("system",), ("user", "instruction")])
        self.assertIs(sent["tools"], TOOL_SPECS)
        self.assertNotIn("tool_choice", sent)
        self.assertNotIn("reasoning_effort", sent)

    async def test_usage_of_the_llm_is_reported_at_the_end(self):
        self.build([response(call("c1"), prompt_tokens=100, completion_tokens=7),
                    response(finish_call(), prompt_tokens=200, completion_tokens=3)])
        await self.run_it()
        usage = self.assert_finished_once("finished")["usage"]
        self.assertEqual(usage, {"prompt_tokens": 300, "completion_tokens": 10, "n_calls": 2,
                                 "rate_limit_hits": 0, "wait_sec": 0.0, "retries": 0})

    async def test_gateway_totals_of_the_client_are_reported_at_the_end(self):
        self.build([response(finish_call())])
        self.llm.rate_limit_hits, self.llm.wait_sec, self.llm.retries = 7, 312.44, 9
        await self.run_it()
        usage = self.assert_finished_once("finished")["usage"]
        self.assertEqual((usage["rate_limit_hits"], usage["wait_sec"], usage["retries"]), (7, 312.4, 9))

    async def test_per_call_gateway_stats_are_in_the_step_note(self):
        self.build([response(call("a")), response(content="chữ"), response(finish_call())])
        self.llm.stats = {"attempts": 3, "rate_limit_hits": 2, "wait_sec": 41.26, "retries": 2}
        await self.run_it()
        for step in self.trajectory.steps:
            self.assertIn("attempts=3", step["note"])
            self.assertIn("rate_limit_hits=2", step["note"])
            self.assertIn("wait_sec=41.3", step["note"])
            self.assertIn("duration_sec=1.0", step["note"])
        self.assertIn("no tool call", self.trajectory.steps[1]["note"])

    async def test_begin_reply_is_called_once_per_reply_before_its_tool_calls(self):
        self.build([response(call("a"), call("b")), response(content="chữ"), response(finish_call("f"))])
        await self.run_it()
        self.assertEqual(self.log.count("toolbox.begin_reply"), 2)      # not for the reply without tool calls
        first = self.log.index("toolbox.begin_reply")
        self.assertEqual(self.log[first + 1], "toolbox.execute:a")
        self.assertLess(self.log.index("toolbox.execute:b"), self.log.index("toolbox.begin_reply", first + 1))

    async def test_objects_without_the_new_optional_members_still_work(self):
        bad = LLMRequestError("bad request", status=400)
        self.build([response(call("a")), bad, bad, response(finish_call())])
        self.toolbox.begin_reply = None
        self.toolbox.observe_reply = None
        self.history.drop_newest_image = None
        self.history.strip_reasoning = None
        result = await self.run_it()
        self.assertEqual(result.status, "finished")

    async def test_the_toolbox_is_told_what_every_reply_says_before_its_tool_calls_run(self):
        thought = dataclasses.replace(response(call("a"), call("b")), reasoning="Ảnh ghi tổng 1.250.000 đ")
        spoken = dataclasses.replace(response(content=" Tôi sẽ ghi file.\n"), reasoning="nghĩ thầm")   # short text must not hide the reading
        self.build([thought, spoken, response(finish_call("f"))], llm_seconds=10.0)
        seen: list[int] = []
        self.toolbox.observe_reply = lambda **details: (seen.append(len(self.toolbox.executed)),
                                                        self.toolbox.replies.append(details))
        await self.run_it()
        self.assertEqual([(told["step"], told["text"]) for told in self.toolbox.replies],
                         [(1, "Ảnh ghi tổng 1.250.000 đ"), (2, "Tôi sẽ ghi file.\nnghĩ thầm"), (3, None)])
        self.assertEqual(seen, [0, 2, 2])
        self.assertEqual(self.toolbox.replies[0]["time_left"], self.settings.deadline_sec - 40 - 10)

    async def test_begin_reply_gets_the_calls_and_the_time_they_have(self):
        first = response(call("a", "view_image", path="/app/a.png"), call("b"))
        self.build([first, response(finish_call("f"))], llm_seconds=10.0)
        await self.run_it()
        self.assertEqual(self.toolbox.begun[0], {"calls": first.tool_calls,
                                                 "time_left": self.settings.deadline_sec - 40 - 10})

    async def test_a_hook_of_the_toolbox_that_fails_does_not_cost_the_step(self):
        self.build([response(call("a")), response(finish_call())])

        async def broken(**details):
            raise RuntimeError("notes")

        self.toolbox.observe_reply = self.toolbox.begin_reply = broken
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.history.tools()[0], ("a", "out:a"))
        self.assertEqual([detail["tool"] for kind, detail in self.trajectory.events if kind == "tool_error"],
                         ["observe_reply", "begin_reply", "observe_reply", "begin_reply"])

    async def test_several_tool_calls_run_in_order_and_each_id_gets_a_result(self):
        self.build([response(call("a"), call("b"), call("c")), response(finish_call())])
        await self.run_it()
        self.assertEqual([c.id for c, _ in self.toolbox.executed[:3]], ["a", "b", "c"])
        self.assertEqual(self.history.tools()[:3], [("a", "out:a"), ("b", "out:b"), ("c", "out:c")])
        self.assertEqual(len(self.trajectory.steps), 2)
        self.assertEqual([c.id for c, _ in self.trajectory.steps[0]["tool_results"]], ["a", "b", "c"])

    async def test_finish_next_to_other_calls_is_not_accepted_and_the_others_run(self):
        # reviewer scenario r11: the final script and `finish` in one reply; the script may have failed unseen
        self.build([response(call("script"), finish_call("f1", "đã ghi"), call("late")),
                    response(finish_call("f2", "đã kiểm tra"))])

        result = await self.run_it()

        self.assertEqual(result, LoopResult("finished", 2, "đã kiểm tra"))
        self.assertEqual([c.id for c, _ in self.toolbox.executed if c.name != "finish"], ["script", "late"])
        answers = dict(self.history.tools())
        self.assertEqual(answers["script"], "out:script")
        self.assertEqual(answers["late"], "out:late")
        self.assertEqual(answers["f1"], prompts.FINISH_NOT_ALONE)
        self.assertEqual([tool_id for tool_id, _ in self.history.tools()[:3]], ["script", "f1", "late"])
        self.assertFalse(self.trajectory.steps[0]["tool_results"][1][1].is_finish)
        self.assertIn("finish_not_alone", self.trajectory.kinds())
        self.assertEqual(self.toolbox.listing_calls, 1)        # the guard only looks at a finish that stands alone

    async def test_finish_next_to_other_calls_does_not_use_up_the_guard_or_the_review(self):
        self.build([response(call("a"), finish_call("f1")), response(finish_call("f2")),
                    response(finish_call("f3", "cuối"))], settings=Settings(finish_review=True))
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 3, "cuối"))
        self.assertEqual(dict(self.history.tools())["f2"], prompts.REVIEW_CHECKLIST)

    async def test_a_tool_that_raises_still_gets_a_result_and_the_rest_run(self):
        self.build([response(call("a"), call("b")), response(finish_call())])
        self.toolbox.raise_on["a"] = RuntimeError("boom")
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual([tool_id for tool_id, _ in self.history.tools()[:2]], ["a", "b"])
        self.assertIn("boom", self.history.tools()[0][1])
        self.assertEqual(self.history.tools()[1][1], "out:b")

    async def test_a_result_the_history_rejects_does_not_lose_the_others_or_the_finish(self):
        self.build([response(call("a"), call("b")), response(finish_call("f", "ổn"))])
        accept = self.history.add_tool_result

        def picky(tool_call, result):
            if tool_call.id in ("a", "f"):
                raise ValueError(f"tool_call_id {tool_call.id!r} is not awaiting a result")
            accept(tool_call, result)

        self.history.add_tool_result = picky
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 2, "ổn"))
        self.assertEqual([tool_id for tool_id, _ in self.history.tools()], ["b"])
        self.assertEqual(len(self.trajectory.steps[0]["tool_results"]), 2)
        self.assertEqual(self.trajectory.kinds().count("history_error"), 2)

    async def test_compaction_is_recorded_as_an_event(self):
        self.build([response(call("a")), response(finish_call())])
        self.history.compact_result = True
        await self.run_it()
        self.assertIn("compact", self.trajectory.kinds())


# ---------------------------------------------------------------- 3: no tool calls

class NoToolCallTests(LoopCase):
    async def test_text_answer_is_nudged_and_next_call_requires_a_tool(self):
        text = response(content="Tôi sẽ đọc file trước.")
        self.build([text, response(call("a")), response(finish_call())])

        result = await self.run_it()

        self.assertEqual(result.status, "finished")
        self.assertEqual(self.history.users(), [prompts.NUDGE_NO_TOOL_CALL])
        self.assertIs(self.history.assistants()[0], text.message)
        self.assertNotIn("tool_choice", self.llm.calls[0])
        self.assertEqual(self.llm.calls[1]["tool_choice"], "required")
        self.assertNotIn("tool_choice", self.llm.calls[2])      # only the turn right after the nudge
        self.assertEqual(len(self.trajectory.steps), 3)         # the text answer is a step too

    async def test_three_text_answers_in_a_row_stop_the_loop(self):
        self.build([response(content="một"), response(content="hai"), response(content="ba"),
                    response(call("never"))])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(result.steps, 3)
        self.assertEqual(result.summary, "ba")
        self.assertEqual(len(self.llm.calls), 3)
        self.assertEqual(len(self.history.users()), 2)
        self.assertIn("no_tool_calls_stop", self.trajectory.kinds())
        self.assert_finished_once("finished")

    async def test_a_tool_call_resets_the_streak(self):
        self.build([response(content="một"), response(content="hai"), response(call("a")),
                    response(content="ba"), response(content="bốn"), response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.steps, 6)
        self.assertEqual(result.summary, "xong")

    async def test_with_nothing_in_the_output_directory_the_nudging_goes_on(self):
        self.build([response(content=f"lời {n}") for n in range(1, 5)] + [response(call("write")),
                                                                         response(finish_call("f", "đã ghi"))],
                   listing=lambda toolbox: "answer.json" if toolbox.executed else "")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 6, "đã ghi"))
        self.assertEqual([sent.get("tool_choice") for sent in self.llm.calls],
                         [None, "required", "required", "required", "required", None])
        self.assertNotIn("no_tool_calls_stop", self.trajectory.kinds())

    async def test_with_nothing_in_the_output_directory_it_still_stops_after_eight(self):
        self.build([response(content=f"lời {n}") for n in range(1, 20)], listing="")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 8, "lời 8"))
        self.assertEqual(len(self.llm.calls), 8)
        self.assertIn("no_tool_calls_stop", self.trajectory.kinds())
        self.assert_finished_once("finished")

    async def test_nudging_an_empty_output_ends_with_the_time(self):
        self.build([response(content=f"lời {n}") for n in range(1, 20)], listing="", llm_seconds=100.0)
        result = await self.run_it()
        self.assertEqual(result, LoopResult("deadline", 6, None))

    async def test_an_unreadable_output_directory_keeps_the_stop_at_three(self):
        self.build([response(content=f"lời {n}") for n in range(1, 20)], listing=RuntimeError("container gone"))
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 3, "lời 3"))


class FinishGuardTests(LoopCase):
    async def test_finish_is_refused_while_the_output_directory_is_empty(self):
        def listing(toolbox):
            return "answer.json" if any(c.id == "write" for c, _ in toolbox.executed) else ""

        self.build([response(finish_call("f1")), response(call("write")), response(finish_call("f2", "ok"))],
                   listing=listing)

        result = await self.run_it()

        self.assertEqual(result, LoopResult("finished", 3, "ok"))
        self.assertEqual(self.history.tools()[0], ("f1", prompts.EMPTY_OUTPUT_REFUSAL))
        self.assertEqual(self.trajectory.steps[0]["tool_results"][0][1].text, prompts.EMPTY_OUTPUT_REFUSAL)
        self.assertFalse(self.trajectory.steps[0]["tool_results"][0][1].is_finish)
        self.assertIn("finish_refused", self.trajectory.kinds())

    async def test_guard_refuses_only_once(self):
        # reviewer scenario r8b: an app-only task has nothing to put in /app/output
        self.build([response(finish_call("f1")), response(finish_call("f2", "đã bấm Lưu")),
                    response(finish_call("f3"))], listing="")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 2, "đã bấm Lưu"))
        self.assertEqual(self.history.tools()[0], ("f1", prompts.EMPTY_OUTPUT_REFUSAL))
        self.assertEqual(len(self.llm.calls), 2)

    async def test_guard_can_be_switched_off(self):
        self.build([response(finish_call())], settings=Settings(require_output_on_finish=False), listing="")
        result = await self.run_it()
        self.assertEqual(result.steps, 1)
        self.assertEqual(self.toolbox.listing_calls, 0)

    async def test_a_listing_that_fails_does_not_block_finish(self):
        self.build([response(finish_call())], listing=RuntimeError("container gone"))
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 1, "xong"))


class FinishReviewTests(LoopCase):
    async def test_review_is_off_by_default(self):
        self.build([response(finish_call())])
        self.assertEqual((await self.run_it()).steps, 1)

    async def test_first_finish_gets_the_checklist_and_the_second_is_accepted(self):
        self.build([response(finish_call("f1", "lần 1")), response(finish_call("f2", "lần 2"))],
                   settings=Settings(finish_review=True))
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 2, "lần 2"))
        self.assertEqual(self.history.tools()[0], ("f1", prompts.REVIEW_CHECKLIST))

    async def test_review_comes_after_the_output_guard(self):
        def listing(toolbox):
            return "answer.json" if any(c.id == "write" for c, _ in toolbox.executed) else ""

        self.build([response(finish_call("f1")), response(call("write")), response(finish_call("f2")),
                    response(finish_call("f3", "cuối"))], settings=Settings(finish_review=True), listing=listing)
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 4, "cuối"))
        texts = dict(self.history.tools())
        self.assertEqual(texts["f1"], prompts.EMPTY_OUTPUT_REFUSAL)
        self.assertEqual(texts["f2"], prompts.REVIEW_CHECKLIST)

    async def test_no_review_once_the_wrap_up_was_announced(self):
        self.build([response(call("slow")), response(finish_call("f1", "kịp"))],
                   settings=Settings(finish_review=True), tool_seconds=450.0)
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 2, "kịp"))


# ---------------------------------------------------------------- 6, 7, 13: time and step limits

class TimeTests(LoopCase):
    async def test_wrap_up_message_is_added_exactly_once(self):
        self.build([response(call("a")), response(call("b")), response(call("c")), response(finish_call())],
                   tool_seconds=215.0)          # steps start at 0, 216, 432 and 648 s
        settings = self.settings
        result = await self.run_it()

        self.assertEqual(result.status, "deadline")
        self.assertEqual(len(self.llm.calls), 3)
        self.assertEqual(self.history.users(), [prompts.WRAP_UP.format(seconds=int(settings.deadline_sec - 432))])
        # the message is in place before the model call that follows it
        self.assertIn(("user", self.history.users()[0]), self.llm.calls[2]["messages"])
        self.assertNotIn(("user", self.history.users()[0]), self.llm.calls[1]["messages"])
        self.assertIn("wrap_up", self.trajectory.kinds())

    async def test_no_model_call_after_the_deadline(self):
        self.build([response(call("a")), response(call("b"))], tool_seconds=600.0)
        result = await self.run_it()
        self.assertEqual(result, LoopResult("deadline", 1, None))
        self.assertEqual(len(self.llm.calls), 1)
        self.assert_finished_once("deadline")

    async def test_time_left_is_passed_to_the_model_and_the_tools(self):
        self.build([response(call("a")), response(finish_call())], llm_seconds=10.0, tool_seconds=30.0)
        await self.run_it()
        deadline = self.settings.deadline_sec
        self.assertEqual(self.llm.calls[0]["time_left"], deadline)
        self.assertEqual(self.toolbox.executed[0][1], deadline - 40 - 10)   # leaves room for one more model call
        self.assertEqual(self.llm.calls[1]["time_left"], deadline - 40)
        self.assertEqual(self.trajectory.steps[0]["elapsed_sec"], 40)

    async def test_a_hanging_command_leaves_time_for_one_more_model_call(self):
        # review3 t2 C: a reply at ~400 s asks for a 180 s command that hangs; the model must get another turn
        self.build([Timed(401.0, response(call("hang"))), response(call("write_output")), response(finish_call())],
                   tool_seconds=0.0)
        await self.run_it()
        self.assertEqual(self.toolbox.executed[0][1], 99.0)             # until 500 s, not until 585 s

    async def test_calls_of_one_reply_share_the_time_given_to_it(self):
        # review3 t2c: two hanging commands in one reply at 462 s; the second must not push past the cap
        self.build([Timed(462.0, response(call("hang1"), call("hang2"), call("hang3"))), response(finish_call())],
                   tool_seconds=38.0)
        await self.run_it()
        self.assertEqual([left for _, left in self.toolbox.executed[:3]], [38.0, 0.0, -38.0])

    async def test_which_reply_counts_as_the_last_one(self):
        for arrives, expected in ((479.5, 20.5), (480.0, 105.0), (530.0, 55.0)):
            with self.subTest(arrives=arrives):
                self.build([Timed(arrives, response(call("a"))), response(finish_call())])
                await self.run_it()
                self.assertEqual(self.toolbox.executed[0][1], expected)

    async def test_tools_of_the_last_reply_may_run_until_the_tool_deadline(self):
        # reviewer scenario r3: the reply arrives half a second before deadline_sec with the final script
        self.build([Timed(539.5, response(call("final_script"), call("check"))), response(finish_call())],
                   tool_seconds=20.0)
        result = await self.run_it()
        self.assertEqual(result, LoopResult("deadline", 1, None))
        self.assertEqual(len(self.llm.calls), 1)                        # no new model call after deadline_sec
        self.assertEqual([c.id for c, _ in self.toolbox.executed], ["final_script", "check"])
        self.assertEqual([left for _, left in self.toolbox.executed], [45.5, 25.5])

    async def test_started_at_defaults_to_now(self):
        self.build([response(finish_call())])
        result = await run_loop(llm=self.llm, toolbox=self.toolbox, history=self.history,
                                trajectory=self.trajectory, settings=self.settings, tool_specs=TOOL_SPECS,
                                clock=self.clock)
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.llm.calls[0]["time_left"], self.settings.deadline_sec)

    async def test_time_spent_before_the_loop_counts(self):
        self.build([response(finish_call())])
        result = await run_loop(llm=self.llm, toolbox=self.toolbox, history=self.history,
                                trajectory=self.trajectory, settings=self.settings, tool_specs=TOOL_SPECS,
                                clock=self.clock, started_at=self.clock.now - 600)
        self.assertEqual(result.status, "deadline")
        self.assertEqual(self.llm.calls, [])

    async def test_max_steps(self):
        self.build([response(call(f"c{i}")) for i in range(10)], settings=Settings(max_steps=3))
        result = await self.run_it()
        self.assertEqual(result, LoopResult("max_steps", 3, None))
        self.assertEqual(len(self.llm.calls), 3)
        self.assert_finished_once("max_steps")


# ---------------------------------------------------------------- the output gate

def view(call_id: str) -> ToolCall:
    return call(call_id, "view_image", path="/app/scan.png")


def wrote(toolbox) -> str:
    """Listing of a toolbox whose /app/output fills when the call "write" runs."""
    return "answer.json" if any(c.id == "write" for c, _ in toolbox.executed) else ""


class OutputGateTests(LoopCase):
    def gate_message(self, at: float) -> str:
        return prompts.OUTPUT_GATE.format(minutes=round(at / 60), seconds=int(self.settings.deadline_sec - at))

    def executed(self) -> list[str]:
        return [c.id for c, _ in self.toolbox.executed]

    async def test_from_the_gate_on_looking_is_refused_while_the_output_is_empty(self):
        self.build([response(view("early")), Timed(300.0, response(call("a"))),
                    response(view("v1"), call("scr", "screen")),
                    response(view("v2"), call("v2x", "screen")), response(finish_call()), response(finish_call())],
                   listing="")
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.executed(), ["early", "a", "scr", "v2x", "fin", "fin"])    # `screen` also acts: never refused
        answers = dict(self.history.tools())
        for refused in ("v1", "v2"):
            self.assertEqual(answers[refused], prompts.OUTPUT_GATE_REFUSAL)
        self.assertEqual(self.history.users(), [self.gate_message(301)])          # said once
        self.assertIn(("user", self.gate_message(301)), self.llm.calls[2]["messages"])
        self.assertNotIn(("user", self.gate_message(301)), self.llm.calls[1]["messages"])
        self.assertEqual([detail for kind, detail in self.trajectory.events if kind.startswith("output_gate")],
                         [{"seconds_left": 239, "announced": True}, {"tool": "view_image", "count": 1},
                          {"tool": "view_image", "count": 2}])
        self.assertEqual([c.id for c, _ in self.trajectory.steps[2]["tool_results"]], ["v1", "scr"])
        self.assertEqual(self.toolbox.listing_calls, 5)     # once per reply for the gate, twice for the finish guard
        self.assertEqual([told["calls"] for told in self.toolbox.begun[2:4]], [[], []])   # nothing to start early

    async def test_the_gate_lifts_for_good_once_a_file_is_there(self):
        self.build([Timed(300.0, response(call("a"))), response(view("v1"), call("write")), response(view("v2")),
                    response(view("v3")), response(finish_call())], listing=wrote)
        await self.run_it()
        self.assertEqual(self.executed(), ["a", "write", "v2", "v3", "fin"])
        self.assertEqual(dict(self.history.tools())["v1"], prompts.OUTPUT_GATE_REFUSAL)
        self.assertEqual([(kind, detail) for kind, detail in self.trajectory.events if kind.startswith("output_gate")][1:],
                         [("output_gate_refused", {"tool": "view_image", "count": 1}),
                          ("output_gate_lifted", {"refusals": 1})])
        self.assertEqual(self.toolbox.listing_calls, 3)        # two for the gate, then only the finish guard's

    async def test_a_view_after_a_write_in_the_same_reply_looks_at_the_output_again(self):
        self.build([Timed(300.0, response(call("a"))),
                    response(view("v0"), call("write", "write_file"), view("v1"), view("v2")),
                    response(view("v3")), response(finish_call())], listing=wrote)
        await self.run_it()
        self.assertEqual(self.executed(), ["a", "write", "v1", "v2", "v3", "fin"])
        self.assertEqual(dict(self.history.tools())["v0"], prompts.OUTPUT_GATE_REFUSAL)     # before the write
        self.assertEqual([kind for kind in self.trajectory.kinds() if kind.startswith("output_gate")],
                         ["output_gate", "output_gate_refused", "output_gate_lifted"])
        self.assertEqual(self.toolbox.listing_calls, 3)     # the gate, the second look, the finish guard

    async def test_the_second_look_happens_once_per_reply_and_only_after_a_writing_call(self):
        self.build([Timed(300.0, response(call("a"))),
                    response(view("v0"), call("sh", "run_shell"), view("v1"), call("sh2", "run_shell"), view("v2")),
                    response(finish_call()), response(finish_call())], listing="")
        await self.run_it()
        self.assertEqual(self.executed(), ["a", "sh", "sh2", "fin", "fin"])
        self.assertEqual(self.toolbox.listing_calls, 1 + 1 + 1 + 2)

    async def test_output_written_in_time_means_no_gate_at_all(self):
        self.build([Timed(300.0, response(call("a"))), response(view("v1")), response(view("v2")),
                    response(finish_call())])
        await self.run_it()
        self.assertEqual(self.executed(), ["a", "v1", "v2", "fin"])
        self.assertEqual(self.history.users(), [])
        self.assertEqual([kind for kind in self.trajectory.kinds() if kind.startswith("output_gate")], [])
        self.assertEqual(self.toolbox.listing_calls, 2)        # one look by the gate, one by the finish guard

    async def test_no_gate_before_its_time_or_when_switched_off(self):
        for settings, seconds in ((Settings(), 290.0), (Settings(output_gate_sec=0), 400.0)):
            with self.subTest(seconds=seconds):
                self.build([Timed(seconds, response(call("a"))), response(view("v1")), response(call("write")),
                            response(finish_call())], settings=settings, listing=wrote)
                await self.run_it()
                self.assertEqual(self.executed(), ["a", "v1", "write", "fin"])
                self.assertEqual(self.history.users(), [])
                self.assertEqual(self.toolbox.listing_calls, 1)

    async def test_the_time_of_the_gate_is_a_setting(self):
        self.build([Timed(120.0, response(call("a"))), response(view("v1")), response(finish_call()),
                    response(finish_call())], settings=Settings(output_gate_sec=100), listing="")
        await self.run_it()
        self.assertEqual(self.executed(), ["a", "fin", "fin"])
        self.assertEqual(self.history.users(), [self.gate_message(120)])

    async def test_a_task_that_owes_no_output_file_has_no_gate(self):
        self.build([Timed(300.0, response(call("a"))), response(view("v1"), call("scr", "screen")),
                    response(finish_call())], settings=Settings(require_output_on_finish=False), listing="")
        self.toolbox.listing = AssertionError("not to be listed")
        await self.run_it()
        self.assertEqual(self.executed(), ["a", "v1", "scr", "fin"])
        self.assertEqual(self.history.users(), [])
        self.assertEqual(self.toolbox.listing_calls, 0)

    async def test_an_unreadable_output_directory_closes_nothing(self):
        self.build([Timed(300.0, response(call("a"))), response(view("v1")), response(finish_call())],
                   listing=RuntimeError("container gone"))
        await self.run_it()
        self.assertEqual(self.executed(), ["a", "v1", "fin"])
        self.assertEqual(self.history.users(), [])

    async def test_the_gate_message_stands_in_for_a_progress_nudge_due_in_the_same_turn(self):
        self.build([Timed(300.0, response(call("a"))), response(call("b")), response(finish_call())],
                   settings=Settings(progress_nudge_sec=240), listing="")
        await self.run_it()
        self.assertEqual(self.history.users(), [self.gate_message(300)])
        self.assertNotIn("progress_nudge", self.trajectory.kinds())

    async def test_a_progress_nudge_sent_earlier_and_the_gate_are_separate_turns(self):
        self.build([Timed(250.0, response(call("a"))), Timed(50.0, response(call("b"))), response(call("c")),
                    response(finish_call())], settings=Settings(progress_nudge_sec=240), listing="")
        await self.run_it()
        self.assertEqual(self.history.users(), [prompts.PROGRESS_NUDGE.format(minutes=4, seconds=290),
                                                self.gate_message(300)])
        self.assertIn(("user", self.history.users()[0]), self.llm.calls[1]["messages"])
        self.assertNotIn(("user", self.history.users()[1]), self.llm.calls[1]["messages"])

    async def test_with_the_wrap_up_due_the_gate_closes_without_a_message_of_its_own(self):
        self.build([Timed(430.0, response(call("a"))), response(view("v1")), response(finish_call())],
                   settings=Settings(progress_nudge_sec=240), listing="")
        await self.run_it()
        self.assertEqual(self.history.users(), [prompts.WRAP_UP.format(seconds=110)])
        self.assertEqual(dict(self.history.tools())["v1"], prompts.OUTPUT_GATE_REFUSAL)
        self.assertIn(("output_gate", {"seconds_left": 110, "announced": False}), self.trajectory.events)

    async def test_the_wrap_up_still_comes_after_the_gate_message(self):
        self.build([Timed(300.0, response(call("a"))), Timed(130.0, response(view("v1"))), response(call("write")),
                    response(finish_call())], listing=wrote)
        await self.run_it()
        self.assertEqual(self.history.users(), [self.gate_message(300), prompts.WRAP_UP.format(seconds=110)])

    async def test_a_model_call_that_is_retried_does_not_list_again(self):
        self.build([Timed(300.0, response(call("a"))), ServiceUnavailableError("503"), ServiceUnavailableError("503"),
                    response(view("v1")), response(finish_call())], listing="")
        await self.run_it()
        self.assertEqual(self.history.users(), [self.gate_message(300)])
        self.assertEqual(self.toolbox.listing_calls, 4)     # replies 1 and 2 (gate), then the two finish guards


# ---------------------------------------------------------------- 8, 9: request errors and empty answers

class RequestErrorTests(LoopCase):
    async def test_context_overflow_compacts_waits_and_retries(self):
        overflow = LLMRequestError("too long", status=400, context_overflow=True)
        self.build([overflow, overflow, response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.history.emergency_compacts, 2)
        self.assertEqual(len(self.llm.calls), 3)
        self.assertEqual(self.sleeps, [2, 4])

    async def test_sixth_rejection_in_a_row_stops_with_error_without_raising(self):
        for bad in (LLMRequestError("too long", status=400, context_overflow=True),
                    LLMRequestError("unprocessable", status=422)):
            with self.subTest(status=bad.status):
                self.build([bad] * 9, listing="")
                result = await self.run_it()
                self.assertEqual(result, LoopResult("error", 0, None))
                self.assertEqual(len(self.llm.calls), 6)
                self.assertEqual(self.sleeps, [2, 4, 8, 15, 15])
                self.assertEqual(self.trajectory.kinds().count("llm_request_error"), 6)
                self.assert_finished_once("error")

    async def test_the_count_restarts_after_a_good_response(self):
        bad = LLMRequestError("too long", status=400, context_overflow=True)
        self.build([bad] * 5 + [response(call("a"))] + [bad] * 5 + [response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.history.emergency_compacts, 10)
        self.assertEqual(self.sleeps, [2, 4, 8, 15, 15] * 2)

    async def test_a_short_burst_of_rejections_does_not_end_the_task(self):
        # review2 a2: "400 policy service error" / 408 for some seconds, then the gateway is fine again
        for status in (400, 408):
            with self.subTest(status=status):
                burst = [LLMRequestError("policy service error", status=status) for _ in range(4)]
                self.build([response(call("a"))] + burst + [response(call("b")), response(finish_call())])
                result = await self.run_it()
                self.assertEqual(result, LoopResult("finished", 3, "xong"))
                self.assertEqual(self.sleeps, [2, 4, 8, 15])

    async def test_a_passing_access_error_is_waited_out_without_touching_the_history(self):
        # review3 t2 B/B2: one 403 "policy service unavailable" or 404 from a healthy gateway
        for status in (401, 403, 404):
            with self.subTest(status=status):
                self.build([response(call("a")), response(content="chưa gọi công cụ"),
                            LLMRequestError("upstream policy service unavailable", status=status),
                            response(call("b")), response(finish_call())])
                result = await self.run_it()
                self.assertEqual(result, LoopResult("finished", 4, "xong"))
                self.assertEqual(self.sleeps, [5])
                self.assertEqual(self.history.emergency_compacts, 0)
                self.assertNotIn("history.drop_newest_image", self.log)
                self.assertEqual(self.llm.calls[3]["tool_choice"], "required")     # the retry is the same request

    async def test_a_minute_of_access_errors_does_not_end_the_task(self):
        # review3 t11: a 60 s wave of 403 from the gateway's policy service
        wave = [LLMRequestError("policy service unavailable", status=403) for _ in range(4)]
        self.build(wave + [response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 1, "xong"))
        self.assertEqual(self.sleeps, [5, 10, 20, 30])

    async def test_access_errors_with_replies_in_between_do_not_add_up(self):
        script = []
        for _ in range(10):
            script += [LLMRequestError("policy service unavailable", status=403), response(call("a"))]
        self.build(script + [response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 11, "xong"))
        self.assertEqual(self.sleeps, [5] * 10)

    async def test_access_errors_that_persist_stop_with_error_without_raising(self):
        self.build([LLMRequestError("no such model", status=404) for _ in range(20)], listing="")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("error", 0, None))
        self.assertEqual(self.sleeps, [5, 10, 20, 30, 30, 30, 30])
        self.assertEqual(len(self.llm.calls), 8)
        self.assertEqual(self.history.emergency_compacts, 0)
        self.assert_finished_once("error")

    async def test_waiting_out_access_errors_is_bounded_by_the_time_left(self):
        denied = LLMRequestError("policy service unavailable", status=403)
        self.build([Timed(523.0, denied), Timed(0.0, denied), Timed(0.0, denied)], listing="")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("deadline", 0, None))
        self.assertEqual(self.sleeps, [5, 10, 2])

    async def test_first_rejection_only_compacts(self):
        self.build([LLMRequestError("bad request", status=400), response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.history.emergency_compacts, 1)
        self.assertNotIn("history.drop_newest_image", self.log)

    async def test_second_rejection_drops_overrides_and_the_newest_image(self):
        bad = LLMRequestError("bad request", status=400)
        self.build([response(content="chưa gọi công cụ"), bad, bad, response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual([sent.get("tool_choice") for sent in self.llm.calls], [None, "required", "required", None])
        self.assertEqual(self.log.count("history.drop_newest_image"), 1)
        self.assertEqual(self.log.count("history.strip_reasoning"), 1)
        last_chat = len(self.log) - 1 - self.log[::-1].index("llm.chat")
        self.assertLess(self.log.index("history.drop_newest_image"), last_chat)     # before the next attempt

    async def test_the_toolbox_forgets_the_image_the_history_took_out(self):
        bad = LLMRequestError("bad request", status=400)
        self.build([response(call("a")), bad, bad, bad, response(finish_call())])
        forgotten = []
        self.toolbox.forget_newest_image = lambda: forgotten.append(len(self.llm.calls))
        await self.run_it()
        self.assertEqual(forgotten, [3])              # with the second rejection, once
        self.build([response(call("a")), bad, bad, response(finish_call())])
        self.history.drop_newest_image = lambda: False            # there was none
        self.toolbox.forget_newest_image = lambda: forgotten.append("no image")
        await self.run_it()
        self.assertEqual(forgotten, [3])

    async def test_later_rejections_do_not_keep_dropping_images(self):
        bad = LLMRequestError("bad request", status=400)
        self.build([bad] * 5 + [response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.log.count("history.drop_newest_image"), 1)
        self.assertEqual(self.history.emergency_compacts, 5)

    async def test_a_rejected_tool_choice_reported_as_overflow_is_dropped_on_the_second_retry(self):
        # reviewer scenario r2a: HTTP 400 code=bad_request is classified as overflow by the client
        rejected = LLMRequestError("tool_choice required is not supported", status=400, context_overflow=True)
        self.build([response(content="Tôi sẽ ghi file."), rejected, rejected, response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual([sent.get("tool_choice") for sent in self.llm.calls], [None, "required", "required", None])

    async def test_waiting_between_rejections_stops_at_the_deadline(self):
        bad = LLMRequestError("policy service error", status=400)
        self.build([Timed(533.0, bad), Timed(0.0, bad), Timed(0.0, bad), response(finish_call())], listing="")
        result = await self.run_it()                 # rejected at 533, 535 and 539 s; 1 s is left for the wait
        self.assertEqual(result, LoopResult("deadline", 0, None))
        self.assertEqual(self.sleeps, [2, 4, 1])
        self.assertEqual(len(self.llm.calls), 3)


class EmptyAnswerTests(LoopCase):
    async def test_empty_length_answer_is_retried_once_with_low_reasoning(self):
        empty = response(content=None, finish_reason="length")
        self.build([empty, response(call("a")), response(finish_call())])

        result = await self.run_it()

        self.assertEqual(result.status, "finished")
        self.assertNotIn("reasoning_effort", self.llm.calls[0])
        self.assertEqual(self.llm.calls[1]["reasoning_effort"], "low")
        self.assertNotIn("reasoning_effort", self.llm.calls[2])
        self.assertNotIn(empty.message, self.history.assistants())
        self.assertEqual(self.history.users(), [])                       # a retry, not a nudge
        self.assertEqual(self.llm.calls[1]["messages"], self.llm.calls[0]["messages"])
        self.assertIs(self.trajectory.steps[0]["response"], empty)      # the response id is still recorded

    async def test_second_empty_length_answer_falls_back_to_the_nudge(self):
        self.build([response(content="", finish_reason="length"), response(content=None, finish_reason="length"),
                    response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.history.users(), [prompts.NUDGE_NO_TOOL_CALL])
        self.assertEqual(len(self.history.assistants()), 1)             # only the finish call, no empty message
        self.assertEqual(self.llm.calls[2]["tool_choice"], "required")
        self.assertEqual(self.llm.calls[2]["reasoning_effort"], "low")

    async def test_endless_empty_length_answers_stop(self):
        self.build([response(content=None, finish_reason="length") for _ in range(10)])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(len(self.llm.calls), 4)        # 1 retry + 3 answers without a tool call
        self.assertEqual(self.history.users(), [prompts.NUDGE_NO_TOOL_CALL])

    async def test_empty_answers_do_not_stack_nudges(self):
        # reviewer scenario r2b: two empty answers in a row must not leave two user messages in a row
        self.build([response(content=None, finish_reason="stop"), response(content="", finish_reason="stop"),
                    response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.history.users(), [prompts.NUDGE_NO_TOOL_CALL])
        self.assertEqual([sent.get("tool_choice") for sent in self.llm.calls], [None, "required", "required"])

    async def test_a_new_nudge_is_added_once_the_model_has_said_something(self):
        self.build([response(content=None), response(content="vẫn chỉ nói"), response(finish_call())])
        await self.run_it()
        self.assertEqual(self.history.users(), [prompts.NUDGE_NO_TOOL_CALL] * 2)

    async def test_empty_answer_that_is_not_length_is_nudged_and_kept_out_of_history(self):
        self.build([response(content=None, finish_reason="stop"), response(finish_call())])
        await self.run_it()
        self.assertEqual(self.history.users(), [prompts.NUDGE_NO_TOOL_CALL])
        self.assertEqual(len(self.history.assistants()), 1)
        self.assertNotIn("reasoning_effort", self.llm.calls[1])


# ---------------------------------------------------------------- 10, 11, 12: failures

class DeadlineInModelCallTests(LoopCase):
    """Reviewer scenarios r1 A/B and r1b: our own deadline cutting a healthy model call is not a gateway error."""

    async def test_deadline_exceeded_from_the_client_ends_with_deadline_and_no_raise(self):
        for listing in ("", "answer.json"):
            with self.subTest(listing=listing):
                self.build([response(call("a")), Timed(539.0, DeadlineExceeded("no time left for the model call"))],
                           listing=listing)
                result = await self.run_it()
                self.assertEqual(result, LoopResult("deadline", 1, None))
                self.assertIn("deadline_in_model_call", self.trajectory.kinds())
                self.assertEqual(self.sleeps, [])
                self.assert_finished_once("deadline")

    async def test_gateway_failure_in_the_last_seconds_after_recent_work_is_a_plain_deadline(self):
        # review2 a2 "503 from t=395": the client's retry budget ran out 5 s before deadline_sec. The model had
        # answered 146 s before the end, so this is a task that ran out of time, whatever is in /app/output.
        for listing in ("", "draft.json"):
            with self.subTest(listing=listing):
                self.build([Timed(394.0, response(call("a"))), Timed(141.0, ServiceUnavailableError("503"))],
                           listing=listing)
                self.assertEqual(await self.run_it(), LoopResult("deadline", 1, None))
                self.assert_finished_once("deadline")
                self.assertEqual(self.sleeps, [5])
                self.assertEqual(len(self.llm.calls), 2)


class GatewayFailureTests(LoopCase):
    async def test_a_failure_with_time_left_is_waited_out_and_the_task_goes_on(self):
        # reviewer scenarios r1 C/D: a short burst of HTTP 500 early in the task, with and without a draft output
        for listing, steps in (("answer.json", 3), ("", 4)):
            with self.subTest(listing=listing):
                self.build([response(call("a")), ServiceUnavailableError("500"), response(call("b")),
                            response(finish_call("f1")), response(finish_call("f2"))], listing=listing)
                result = await self.run_it()
                self.assertEqual(result, LoopResult("finished", steps, "xong"))
                self.assertEqual(self.sleeps, [5])
                kind, detail = self.trajectory.events[0]
                self.assertEqual(kind, "infra_error")
                self.assertIn("ServiceUnavailableError", str(detail))
                self.assert_finished_once("finished")

    async def test_backoff_grows_and_restarts_after_a_good_reply(self):
        down = [RateLimitError("429") for _ in range(4)]
        self.build(down + [response(call("a")), APIConnectionError("reset"), response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")
        self.assertEqual(self.sleeps, [5, 10, 20, 20, 5])
        self.assertEqual(result.steps, 2)               # failed calls are not steps

    async def test_gateway_still_down_at_the_end_is_reraised_when_nothing_was_produced(self):
        for listing in ("", RuntimeError("container gone")):
            with self.subTest(listing=listing):
                errors = [ServiceUnavailableError(f"503 #{n}") for n in range(60)]
                self.build([response(call("a"))] + errors, listing=listing)
                with self.assertRaises(ServiceUnavailableError) as caught:
                    await self.run_it()
                made = len(self.llm.calls) - 1
                self.assertIs(caught.exception, errors[made - 1])       # the most recent failure
                self.assertGreaterEqual(self.clock.now - 1000.0, self.settings.deadline_sec)
                self.assertIn("gateway_down_at_end", self.trajectory.kinds())
                self.assert_finished_once("error")

    async def test_gateway_still_down_at_the_end_returns_normally_when_output_exists(self):
        # drafted or finished work is never thrown away for the sake of a rerun
        self.build([response(call("a"))] + [ServiceUnavailableError("503") for _ in range(60)],
                   listing="answer.json")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("deadline", 1, None))
        self.assertIn("gateway_down_at_end", self.trajectory.kinds())
        self.assert_finished_once("deadline")

    async def test_gateway_still_down_at_the_end_is_never_raised_when_the_setting_is_off(self):
        self.build([ServiceUnavailableError("503") for _ in range(60)], settings=Settings(raise_infra_errors=False),
                   listing="")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("deadline", 0, None))
        self.assertEqual(self.toolbox.listing_calls, 0)
        self.assert_finished_once("deadline")

    async def test_recovered_gateway_then_out_of_time_is_a_plain_deadline(self):
        self.build([RateLimitError("429"), response(call("a")), response(call("b"))], tool_seconds=300.0)
        result = await self.run_it()
        self.assertEqual(result, LoopResult("deadline", 2, None))
        self.assert_finished_once("deadline")

    async def test_the_wait_never_goes_past_the_deadline(self):
        errors = [RateLimitError("a"), RateLimitError("b"), RateLimitError("c")]
        self.build([Timed(507.0, errors[0]), Timed(0.0, errors[1]), Timed(0.0, errors[2])], listing="")
        with self.assertRaises(RateLimitError) as caught:
            await self.run_it()
        self.assertEqual(self.sleeps, [5, 10, 18])      # 18 s were left when the third wait of 20 s was due
        self.assertEqual(self.clock.now - 1000.0, self.settings.deadline_sec)
        self.assertIs(caught.exception, errors[2])
        self.assertEqual(len(self.llm.calls), 3)

    async def test_starved_by_rate_limits_for_the_whole_task(self):
        # review2 a2: 429 from the first request on; the client waits inside chat() until our deadline
        for listing, raised in (("", True), (RuntimeError("container gone"), True), ("draft.json", False)):
            with self.subTest(listing=listing):
                starving = RateLimitError("429")
                self.build([Timed(540.0, DeadlineExceeded(gateway_error=starving))], listing=listing)
                if raised:
                    with self.assertRaises(RateLimitError) as caught:
                        await self.run_it()
                    self.assertIs(caught.exception, starving)
                    self.assert_finished_once("error")
                else:
                    self.assertEqual(await self.run_it(), LoopResult("deadline", 0, None))
                    self.assert_finished_once("deadline")
                self.assertEqual(self.sleeps, [])

    async def test_only_a_long_outage_is_reraised(self):
        # review3 t2 A: an app-only task (nothing ever goes to /app/output) saved its answers in the app, then the
        # shared gateway answered 429 until the deadline. Ordinary congestion must not throw that work away.
        for last_reply_at, raised in ((400.0, False), (361.0, False), (360.0, True), (120.0, True)):
            with self.subTest(last_reply_at=last_reply_at):
                congested = RateLimitError("429")
                self.build([Timed(last_reply_at, response(call("save_in_app"))),
                            Timed(540.0 - last_reply_at, DeadlineExceeded(gateway_error=congested))], listing="")
                if raised:
                    with self.assertRaises(RateLimitError) as caught:
                        await self.run_it()
                    self.assertIs(caught.exception, congested)
                    self.assert_finished_once("error")
                else:
                    self.assertEqual(await self.run_it(), LoopResult("deadline", 1, None))
                    self.assert_finished_once("deadline")
                kind, detail = self.trajectory.events[-1]
                self.assertEqual(kind, "gateway_down_at_end")
                self.assertEqual((detail["raised"], detail["no_reply_for_sec"]), (raised, 540.0 - last_reply_at))

    async def test_the_outage_length_that_counts_is_a_setting(self):
        for minimum, raised in ((100.0, True), (150.0, False)):
            with self.subTest(minimum=minimum):
                self.build([Timed(400.0, response(call("a"))),
                            Timed(140.0, DeadlineExceeded(gateway_error=RateLimitError("429")))], listing="")
                self.settings.raise_infra_min_outage_sec = minimum
                if raised:
                    with self.assertRaises(RateLimitError):
                        await self.run_it()
                else:
                    self.assertEqual((await self.run_it()).status, "deadline")

    async def test_a_gateway_that_never_answered_is_reraised_however_short_the_run(self):
        error = ServiceUnavailableError("503")
        self.build([Timed(30.0, error)], listing="")
        self.settings.deadline_sec = 35.0
        with self.assertRaises(ServiceUnavailableError) as caught:
            await self.run_it()
        self.assertIs(caught.exception, error)
        self.assertIsNone(self.trajectory.events[-1][1]["no_reply_for_sec"])

    async def test_a_long_outage_with_output_present_still_returns_normally(self):
        for outage in ([Timed(241.0, DeadlineExceeded(gateway_error=ServiceUnavailableError("b")))],
                       [Timed(150.0, ServiceUnavailableError("a")),
                        Timed(85.0, DeadlineExceeded(gateway_error=ServiceUnavailableError("b")))]):
            for listing in ("", "draft.json"):
                with self.subTest(parts=len(outage), listing=listing):
                    self.build([Timed(299.0, response(call("a")))] + list(outage), listing=listing)
                    if listing:
                        self.assertEqual(await self.run_it(), LoopResult("deadline", 1, None))
                    else:
                        with self.assertRaises(ServiceUnavailableError) as caught:
                            await self.run_it()
                        self.assertEqual(str(caught.exception), "b")        # the latest failure

    async def test_a_reply_too_slow_for_the_request_timeout_keeps_the_draft(self):
        # old reviewer scenario r1 E: every attempt times out with time left, a draft output exists
        timeouts = [Timed(250.0, APIConnectionError("request to the gateway timed out")) for _ in range(5)]
        self.build([response(call("draft"))] + timeouts, listing="answer.json")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("deadline", 1, None))

    async def test_a_healthy_request_clipped_by_the_deadline_clears_an_earlier_failure(self):
        # the gateway failed, then accepted a request again; that request just did not finish in time
        self.build([response(call("a")), Timed(150.0, ServiceUnavailableError("503")),
                    Timed(380.0, DeadlineExceeded(gateway_error=None))], listing="")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("deadline", 1, None))
        self.assertNotIn("gateway_down_at_end", self.trajectory.kinds())

    async def test_the_latest_gateway_failure_is_the_one_reraised(self):
        first, last = ServiceUnavailableError("503"), APIConnectionError("request to the gateway timed out")
        self.build([response(call("a")), Timed(150.0, first), Timed(380.0, last)], listing="")
        with self.assertRaises(APIConnectionError) as caught:
            await self.run_it()                         # the second failure came 4 s before deadline_sec
        self.assertIs(caught.exception, last)
        self.assertEqual(self.sleeps, [5, 4])
        self.assert_finished_once("error")

    async def test_only_gateway_errors_are_ever_reraised(self):
        self.build([Timed(540.0, DeadlineExceeded(gateway_error=ValueError("not an infra error")))], listing="")
        self.assertEqual(await self.run_it(), LoopResult("deadline", 0, None))

    async def test_failed_call_stats_are_recorded_with_the_event(self):
        self.build([ServiceUnavailableError("503"), response(finish_call())])
        self.llm.stats = {"attempts": 4, "rate_limit_hits": 0, "wait_sec": 30.0, "retries": 3}
        await self.run_it()
        kind, detail = self.trajectory.events[0]
        self.assertEqual(detail["gateway"]["attempts"], 4)
        self.assertEqual(detail["retry_in_sec"], 5)


class StepErrorTests(LoopCase):
    async def test_an_unexpected_exception_is_recorded_and_the_loop_goes_on(self):
        self.build([ValueError("bad json"), response(call("a")), response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 2, "xong"))
        kind, detail = self.trajectory.events[0]
        self.assertEqual(kind, "step_error")
        self.assertIn("ValueError", str(detail))
        self.assertIn("bad json", str(detail))

    async def test_five_exceptions_in_a_row_stop_with_error(self):
        self.build([ValueError("x")] * 5 + [response(finish_call())], listing="")
        result = await self.run_it()
        self.assertEqual(result, LoopResult("error", 0, None))
        self.assertEqual(len(self.llm.calls), 5)
        self.assert_finished_once("error")

    async def test_the_count_restarts_after_a_good_step(self):
        self.build([ValueError("x")] * 4 + [response(call("a"))] + [ValueError("x")] * 4 + [response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result.status, "finished")

    async def test_a_broken_history_cannot_crash_the_loop(self):
        self.build([response(call("a"))] * 10)
        self.history.add_assistant = None        # calling it raises TypeError on every step
        result = await self.run_it()
        self.assertEqual(result.status, "error")
        self.assertEqual(len(self.llm.calls), 5)
        self.assert_finished_once("error")


class CancellationTests(LoopCase):
    async def test_cancellation_during_a_model_call_is_recorded_and_reraised(self):
        self.build([response(call("a")), asyncio.CancelledError()])
        with self.assertRaises(asyncio.CancelledError):
            await self.run_it()
        finish = self.assert_finished_once("cancelled")
        self.assertEqual(finish["usage"]["n_calls"], 1)

    async def test_cancellation_during_a_tool_is_recorded_and_reraised(self):
        first = response(call("a"), call("b"))
        self.build([first])
        self.toolbox.raise_on["b"] = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.run_it()
        self.assert_finished_once("cancelled")
        # the response that was being worked on is in the trajectory, with what was done so far
        self.assertIs(self.trajectory.steps[0]["response"], first)
        self.assertEqual([c.id for c, _ in self.trajectory.steps[0]["tool_results"]], ["a"])

    async def test_a_real_task_cancel_goes_through(self):
        self.build([response(call("a"))])
        started = asyncio.Event()

        async def hang(tool_call, *, time_left):
            started.set()
            await asyncio.sleep(3600)

        self.toolbox.execute = hang
        task = asyncio.ensure_future(self.run_it())
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_finished_once("cancelled")



# ---------------------------------------------------------------- model fallback

class SwitchingLLM(FakeLLM):
    """Like the real client once its main model is shut out: during call number `switch_in` it moves to the
    fallback model, whatever that call then ends with."""

    switch_in = 1
    fallback_used = False

    async def chat(self, messages, **kwargs):
        if len(self.calls) + 1 == self.switch_in:
            self.fallback_used = True
            self.fallback_from, self.fallback_to = "gw/v-pro", "gw/v-swift"
            self.fallback_at_sec, self.fallback_after_sec = 131.26, 120.04
        return await super().chat(messages, **kwargs)


class ModelFallbackTests(LoopCase):
    def build(self, script, **kwargs):
        super().build(script, **kwargs)
        self.llm = SwitchingLLM(script, clock=self.clock, log=self.log, seconds_per_call=self.llm.seconds_per_call)

    def fallbacks(self):
        return [detail for kind, detail in self.trajectory.events if kind == "model_fallback"]

    async def test_the_switch_is_one_event_and_the_run_goes_on(self):
        self.build([Timed(140.0, response(call("a"))), response(call("b")), response(finish_call())])
        result = await self.run_it()
        self.assertEqual(result, LoopResult("finished", 3, "xong"))
        self.assertEqual(self.fallbacks(), [{"from": "gw/v-pro", "to": "gw/v-swift", "elapsed_sec": 131.3,
                                             "rate_limited_sec": 120.0}])
        self.assertEqual(self.trajectory.kinds().count("model_fallback"), 1)
        self.assertNotIn("infra_error", self.trajectory.kinds())
        self.assertNotIn("gateway_down_at_end", self.trajectory.kinds())

    async def test_no_event_without_a_switch(self):
        self.build([response(call("a")), response(finish_call())])
        self.llm.switch_in = 0
        await self.run_it()
        self.assertEqual(self.fallbacks(), [])

    async def test_a_reply_after_the_switch_ends_the_outage(self):
        # 130 s of 429s inside the first call, then the fallback answers and works to the deadline with nothing in
        # /app/output: an ordinary deadline, not a gateway error for the runner
        script = [Timed(135.0, response(call("first")))] + [Timed(45.0, response(call(f"c{i}"))) for i in range(9)]
        self.build(script, listing="")
        result = await self.run_it()
        self.assertEqual(result.status, "deadline")
        self.assert_finished_once("deadline")
        self.assertEqual(len(self.fallbacks()), 1)

    async def test_fallback_shut_out_too_is_the_outage_it_was(self):
        # the switch happened, no reply ever came: the same outcome as before there was a fallback
        for listing, raised in (("", True), ("draft.json", False)):
            with self.subTest(listing=listing):
                starving = RateLimitError("429")
                self.build([Timed(540.0, DeadlineExceeded(gateway_error=starving))], listing=listing)
                if raised:
                    with self.assertRaises(RateLimitError) as caught:
                        await self.run_it()
                    self.assertIs(caught.exception, starving)
                    self.assert_finished_once("error")
                else:
                    self.assertEqual(await self.run_it(), LoopResult("deadline", 0, None))
                self.assertEqual(len(self.fallbacks()), 1)
                kind, detail = self.trajectory.events[-1]
                self.assertEqual((kind, detail["raised"], detail["no_reply_for_sec"]),
                                 ("gateway_down_at_end", raised, None))

    async def test_a_later_outage_of_the_fallback_counts_from_its_last_reply(self):
        for last_reply_at, raised in ((400.0, False), (300.0, True)):
            with self.subTest(last_reply_at=last_reply_at):
                self.build([Timed(last_reply_at, response(call("a"))),
                            Timed(540.0 - last_reply_at, DeadlineExceeded(gateway_error=RateLimitError("429")))],
                           listing="")
                if raised:
                    with self.assertRaises(RateLimitError):
                        await self.run_it()
                else:
                    self.assertEqual((await self.run_it()).status, "deadline")
                self.assertEqual(len(self.fallbacks()), 1)

    async def test_an_undone_switch_is_an_event_of_its_own(self):
        self.build([response(call("a")), response(finish_call())])
        self.llm.switch_in = 0
        self.llm.fallback_refused = {"model": "gw/v-swift", "status": 404, "at_sec": 120.0}
        await self.run_it()
        self.assertEqual([detail for kind, detail in self.trajectory.events if kind == "model_fallback_refused"],
                         [{"model": "gw/v-swift", "status": 404, "at_sec": 120.0}])
        self.assertEqual(self.fallbacks(), [])

    async def test_the_switch_is_recorded_when_the_call_is_cancelled(self):
        self.build([asyncio.CancelledError()])
        with self.assertRaises(asyncio.CancelledError):
            await self.run_it()
        self.assertEqual(len(self.fallbacks()), 1)
        self.assert_finished_once("cancelled")



class RefusedFallbackTrialTests(LoopCase):
    """Review 2, item 3, with the real client: the main model answers 429 to the end and the fallback model
    refuses the request. The trial must end as it does with the fallback off, in the error the runner reruns."""

    async def trial(self, fallback_model, swift_status=404, listing=""):
        from tests.test_llm import KEY, PRO, ByModel, shut_out, status_error
        from vharness import llm as llm_module

        llm_module.reset_limiters()
        self.build([], listing=listing)

        async def sleep(seconds):
            self.clock.advance(seconds)
            await asyncio.sleep(0)

        self.gateway = ByModel(self.clock, pro=shut_out, swift=lambda t: status_error(swift_status, "model not found"))
        self.settings = Settings(model=PRO, fallback_model=fallback_model)
        self.llm = llm_module.LLMClient(base_url="http://gateway.invalid/v1", api_key=KEY, settings=self.settings,
                                        client=self.gateway, sleep=sleep, clock=self.clock,
                                        started_at=self.clock.now)
        started = self.clock.now
        try:
            ending = await self.run_it()
        except Exception as exc:
            ending = (type(exc).__name__, str(exc))
        events = [(kind, detail) for kind, detail in self.trajectory.events if kind != "model_fallback_refused"]
        return {"ending": ending, "final": self.trajectory.finishes, "steps": self.trajectory.steps,
                "kinds": [kind for kind, _ in events], "last": events[-1][1],
                "elapsed": round(self.clock.now - started, -1), "models": set(self.gateway.models())}

    async def test_same_ending_as_with_the_fallback_off(self):
        with unittest.mock.patch.dict("os.environ"):
            import os
            os.environ.pop("VNPTAI_MODELS", None)
            for listing in ("", "draft.json"):
                plain = await self.trial("", listing=listing)
                self.assertEqual(plain["models"], {plain["models"].copy().pop()})
                self.assertEqual(plain["ending"][0] if listing == "" else plain["ending"].status,
                                 "RateLimitError" if listing == "" else "deadline")
                for status in (404, 403, 401, 400):
                    with self.subTest(status=status, listing=listing):
                        got = await self.trial("v-swift", status, listing=listing)
                        self.assertEqual(len(got["models"]), 2)     # the fallback was tried
                        self.assertIn("model_fallback_refused", self.trajectory.kinds())
                        self.assertNotIn("model_fallback", self.trajectory.kinds())
                        self.assertNotIn("llm_request_error", self.trajectory.kinds())
                        for name in ("ending", "kinds", "last", "elapsed", "steps"):
                            self.assertEqual(got[name], plain[name], name)
                        self.assertEqual([f["status"] for f in got["final"]], [f["status"] for f in plain["final"]])


if __name__ == "__main__":
    unittest.main()

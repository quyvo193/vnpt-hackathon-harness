import asyncio
import json
import selectors
import types
import unittest
from unittest import mock

import httpx2
import openai
from openai.types.chat import ChatCompletion

from vharness import llm
from vharness.contracts import INFRA_ERROR_NAMES, LLMRequestError, Settings

KEY = "sk-test-SECRET-0123456789"
PRO = "vnptai-hackathon-2026/v-pro"
FLASH = "vnptai-hackathon-2026/v-flash"
SWIFT = "vnptai-hackathon-2026/v-swift"
REQ = httpx2.Request("POST", "http://gateway.invalid/v1/chat/completions")


def completion(content="ok", *, tool_calls=None, usage=True, **message_extra):
    message = {"role": "assistant", "content": content, **message_extra}
    if tool_calls is not None:
        message["tool_calls"] = [
            {"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in tool_calls
        ]
    data = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": PRO,
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}
    if usage:
        data["usage"] = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
    return ChatCompletion.model_validate(data)


def status_error(status, message="boom", code=None):
    cls = {400: openai.BadRequestError, 403: openai.PermissionDeniedError, 404: openai.NotFoundError,
           422: openai.UnprocessableEntityError, 429: openai.RateLimitError}.get(status)
    if cls is None:
        cls = openai.InternalServerError if status >= 500 else openai.APIStatusError
    body = {"message": message, "code": code}
    return cls(f"Error code: {status} - {body}", response=httpx2.Response(status, request=REQ), body=body)


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


class Fake:
    """Replays outcomes; the last one repeats."""

    def __init__(self, *outcomes, clock=None, request_sec=0.0):
        self.outcomes = list(outcomes)
        self.calls = []
        self.clock = clock
        self.request_sec = request_sec
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.clock:
            self.clock.now += self.request_sec
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def make(*outcomes, request_sec=0.0, **settings):
    llm.reset_limiters()
    clock = Clock()
    fake = Fake(*outcomes, clock=clock, request_sec=request_sec)
    settings.setdefault("model", PRO)
    client = llm.LLMClient(base_url="http://gateway.invalid/v1", api_key=KEY, settings=Settings(**settings),
                           client=fake, sleep=clock.sleep, clock=clock)
    return client, fake, clock


MSGS = [{"role": "user", "content": "xin chào"}]


class RequestTest(unittest.IsolatedAsyncioTestCase):
    async def test_defaults(self):
        client, fake, _ = make(completion())
        await client.chat(MSGS)
        self.assertEqual(fake.calls[0], {"model": PRO, "messages": MSGS, "max_tokens": 8192,
                                         "temperature": 0.0, "stream": False, "reasoning_effort": "medium",
                                         "timeout": 120.0})

    async def test_overrides_and_tools(self):
        client, fake, _ = make(completion())
        tools = [{"type": "function", "function": {"name": "f"}}]
        await client.chat(MSGS, tools=tools, tool_choice="required", model=SWIFT, max_tokens=5,
                          reasoning_effort=None)
        self.assertEqual(fake.calls[0], {"model": SWIFT, "messages": MSGS, "max_tokens": 5, "temperature": 0.0,
                                         "stream": False, "tools": tools, "tool_choice": "required",
                                         "timeout": 120.0})

    async def test_reasoning_per_model(self):
        thinking = {"chat_template_kwargs": {"enable_thinking": True}}
        for model in (FLASH, SWIFT):
            client, fake, _ = make(completion(), model=model)
            await client.chat(MSGS)
            self.assertEqual(fake.calls[0]["extra_body"], thinking)
            self.assertNotIn("reasoning_effort", fake.calls[0])
        client, fake, _ = make(completion())
        await client.chat(MSGS, reasoning_effort="xhigh")
        self.assertEqual(fake.calls[0]["reasoning_effort"], "xhigh")
        self.assertNotIn("extra_body", fake.calls[0])
        for model in (PRO, FLASH):
            client, fake, _ = make(completion(), model=model, reasoning_effort=None)
            await client.chat(MSGS)
            self.assertNotIn("extra_body", fake.calls[0])
            self.assertNotIn("reasoning_effort", fake.calls[0])

    async def test_default_sdk_client(self):
        client = llm.LLMClient(base_url="http://gateway.invalid/v1", api_key=KEY,
                               settings=Settings(llm_call_timeout_sec=33))
        self.assertIsInstance(client._client, openai.AsyncOpenAI)
        self.assertEqual(client._client.max_retries, 0)
        self.assertEqual(client._client.timeout, 33)


class ResponseTest(unittest.IsolatedAsyncioTestCase):
    async def test_fields_message_and_totals(self):
        client, _, _ = make(completion("chào", reasoning_content="nghĩ", refusal=None, annotations=[]))
        r = await client.chat(MSGS)
        self.assertEqual((r.id, r.model, r.content, r.reasoning, r.finish_reason),
                         ("chatcmpl-1", PRO, "chào", "nghĩ", "stop"))
        self.assertEqual((r.prompt_tokens, r.completion_tokens, r.tool_calls), (10, 3, []))
        self.assertEqual(r.message, {"role": "assistant", "content": "chào", "reasoning_content": "nghĩ"})
        await client.chat(MSGS)
        self.assertEqual((client.total_prompt_tokens, client.total_completion_tokens, client.n_calls), (20, 6, 2))

    async def test_tool_calls(self):
        calls = [("a", "sh", '{"command": "ls"}'), ("b", "sh", "{oops"), ("c", "sh", "[1]")]
        client, _, _ = make(completion(None, tool_calls=calls, usage=False))
        r = await client.chat(MSGS)
        self.assertEqual([c.arguments for c in r.tool_calls], [{"command": "ls"}, None, None])
        self.assertEqual([c.raw_arguments for c in r.tool_calls], [c[2] for c in calls])
        self.assertEqual([(c.id, c.name) for c in r.tool_calls], [("a", "sh"), ("b", "sh"), ("c", "sh")])
        self.assertEqual((r.prompt_tokens, r.completion_tokens, r.reasoning), (0, 0, None))
        self.assertEqual(set(r.message), {"role", "content", "tool_calls"})
        self.assertIsNone(r.message["content"])
        self.assertEqual(r.message["tool_calls"][1],
                         {"id": "b", "type": "function", "function": {"name": "sh", "arguments": "{}"}})
        self.assertEqual([c["function"]["arguments"] for c in r.message["tool_calls"]],
                         ['{"command": "ls"}', "{}", "{}"])
        json.dumps(r.message)


class RetryTest(unittest.IsolatedAsyncioTestCase):
    async def give_up(self, client):
        try:
            await client.chat(MSGS)
        except Exception as e:
            self.assertIn(type(e).__name__, INFRA_ERROR_NAMES)
            self.assertNotIn(KEY, str(e))
            return e
        self.fail("did not raise")

    async def test_recovers(self):
        client, fake, clock = make(status_error(503), openai.APIConnectionError(request=REQ),
                                   openai.APITimeoutError(request=REQ), completion())
        self.assertEqual((await client.chat(MSGS)).content, "ok")
        self.assertEqual(clock.sleeps, [2, 4, 8])
        self.assertEqual(client.n_calls, 1)

    async def test_backoff_and_budget(self):
        error = status_error(503)
        client, fake, clock = make(error, llm_retry_budget_sec=80)
        self.assertIs(await self.give_up(client), error)
        self.assertEqual(clock.sleeps, [2, 4, 8, 16, 20, 20])

    async def test_rate_limit_pauses_grow_and_ignore_retry_budget(self):
        client, fake, clock = make(*[status_error(429)] * 8, completion(), llm_retry_budget_sec=1)
        await client.chat(MSGS, time_left=500)
        self.assertEqual(clock.sleeps, [3, 4.5, 6.75, 10, 10, 10, 10, 10])
        await client.chat(MSGS)
        self.assertEqual(len(clock.sleeps), 8)

    async def test_pause_resets_after_success(self):
        error = status_error(429)
        client, _, clock = make(error, error, completion(), error, completion())
        await client.chat(MSGS)
        await client.chat(MSGS)
        self.assertEqual(clock.sleeps, [3, 4.5, 3])

    async def test_rate_limit_without_time_left_capped_at_300(self):
        error = status_error(429)
        client, _, clock = make(error)
        self.assertIs(await self.give_up(client), error)
        self.assertTrue(280 <= sum(clock.sleeps) <= 300, sum(clock.sleeps))

    async def test_rate_limit_until_deadline(self):
        client, _, clock = make(status_error(429))
        with self.assertRaises(llm.DeadlineExceeded):
            await client.chat(MSGS, time_left=50)
        self.assertLess(clock.now, 50)
        self.assertNotIn(llm.DeadlineExceeded.__name__, INFRA_ERROR_NAMES)

    async def test_retry_budget_ignores_rate_limit_waiting(self):
        client, _, _ = make(*[status_error(429)] * 6, status_error(503), completion(), llm_retry_budget_sec=10)
        self.assertEqual((await client.chat(MSGS)).content, "ok")

    async def test_time_left_and_request_time_count(self):
        client, _, clock = make(status_error(503))
        with self.assertRaises(llm.DeadlineExceeded):
            await client.chat(MSGS, time_left=7)
        self.assertEqual(clock.sleeps, [2, 4])
        client, fake, clock = make(status_error(503), request_sec=100)
        await self.give_up(client)
        self.assertEqual((len(fake.calls), clock.sleeps), (2, [2]))

    async def test_request_timeout_shrinks_with_time_left(self):
        client, fake, _ = make(status_error(503), completion(), request_sec=10)
        fake.outcomes.insert(0, status_error(503))
        await client.chat(MSGS, time_left=100)
        # attempts start at 0, 10+2 and 22+4 seconds
        self.assertEqual([c["timeout"] for c in fake.calls], [100, 88, 74])

    async def test_request_timeout_limits(self):
        client, fake, _ = make(completion(), llm_call_timeout_sec=30)
        await client.chat(MSGS, time_left=500)
        await client.chat(MSGS)
        await client.chat(MSGS, time_left=12)
        await client.chat(MSGS, time_left=1)        # floor
        self.assertEqual([c["timeout"] for c in fake.calls], [30, 30, 12, 5])

    async def test_no_time_left_sends_nothing(self):
        for time_left in (0, -3):
            client, fake, _ = make(completion())
            with self.assertRaises(llm.DeadlineExceeded):
                await client.chat(MSGS, time_left=time_left)
            self.assertEqual(fake.calls, [])

    async def test_time_used_up_by_backoff(self):
        error = status_error(503)
        client, fake, clock = make(error)
        with self.assertRaises(llm.DeadlineExceeded):
            await client.chat(MSGS, time_left=2)     # the 2 s backoff would use all of it
        self.assertEqual((len(fake.calls), clock.sleeps), (1, []))

    async def test_connection_error_unchanged(self):
        error = openai.APIConnectionError(request=REQ)
        client, _, _ = make(error, llm_retry_budget_sec=5)
        self.assertIs(await self.give_up(client), error)

    async def test_timeout_is_renamed(self):
        client, _, _ = make(openai.APITimeoutError(request=REQ), llm_retry_budget_sec=5)
        self.assertEqual(type(await self.give_up(client)).__name__, "APIConnectionError")

    async def test_plain_500_capped(self):
        client, fake, _ = make(status_error(500))
        await self.give_up(client)
        self.assertEqual(len(fake.calls), 3)

    async def test_unmapped_5xx(self):
        error = openai.APIStatusError("x", response=httpx2.Response(503, request=REQ), body=None)
        client, _, _ = make(error, llm_retry_budget_sec=5)
        self.assertEqual(type(await self.give_up(client)).__name__, "ServiceUnavailableError")

    async def test_malformed_success(self):
        empty = ChatCompletion.model_construct(id="x", choices=[])
        for bad in (empty, ChatCompletion.model_construct(choices=None), "<html>",
                    json.JSONDecodeError("bad", "", 0)):
            client, _, clock = make(bad, completion())
            self.assertEqual((await client.chat(MSGS)).content, "ok")
            self.assertEqual(clock.sleeps, [2])
            client, _, _ = make(bad, llm_retry_budget_sec=5)
            self.assertEqual(type(await self.give_up(client)).__name__, "InternalServerError")

    async def test_body_cut_inside_a_character(self):
        cut = UnicodeDecodeError("utf-8", b"\\xe1\\xbb", 0, 2, "unexpected end of data")
        client, _, clock = make(cut, completion())
        self.assertEqual((await client.chat(MSGS)).content, "ok")
        self.assertEqual(clock.sleeps, [2])
        client, _, _ = make(cut, llm_retry_budget_sec=5)
        self.assertEqual(type(await self.give_up(client)).__name__, "APIConnectionError")

    async def test_cancelled_propagates(self):
        client, fake, _ = make(asyncio.CancelledError())
        with self.assertRaises(asyncio.CancelledError):
            await client.chat(MSGS)
        self.assertEqual(len(fake.calls), 1)

        async def cancel(_):
            raise asyncio.CancelledError

        client, _, _ = make(status_error(503))
        client._sleep = cancel
        with self.assertRaises(asyncio.CancelledError):
            await client.chat(MSGS)


class Hang:
    """A create() that never answers on its own."""

    def __init__(self):
        self.calls = []
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        await asyncio.Event().wait()


class WallClockTest(unittest.IsolatedAsyncioTestCase):
    def client(self, **settings):
        llm.reset_limiters()
        fake, clock = Hang(), Clock()
        settings.setdefault("model", PRO)
        return llm.LLMClient(base_url="http://g.invalid", api_key=KEY, settings=Settings(**settings),
                             client=fake, sleep=clock.sleep, clock=clock), fake

    async def test_full_timeout_is_a_gateway_error(self):
        client, fake = self.client(llm_call_timeout_sec=0.01, llm_retry_budget_sec=5)
        for time_left in (None, 100):
            with self.assertRaises(Exception) as ctx:
                await asyncio.wait_for(client.chat(MSGS, time_left=time_left), 2)
            self.assertEqual(type(ctx.exception).__name__, "APIConnectionError")

    async def test_clipped_timeout_is_deadline(self):
        client, fake = self.client()
        with mock.patch.object(llm, "_MIN_REQUEST_TIMEOUT", 0.0):
            with self.assertRaises(llm.DeadlineExceeded):
                await asyncio.wait_for(client.chat(MSGS, time_left=0.01), 2)
        self.assertEqual(len(fake.calls), 1)

    async def test_clipped_sdk_timeout_is_deadline(self):
        client, fake, _ = make(openai.APITimeoutError(request=REQ))
        with self.assertRaises(llm.DeadlineExceeded):
            await client.chat(MSGS, time_left=60)
        self.assertEqual(len(fake.calls), 1)


class Gate:
    """A create() whose calls finish only when the test says so."""

    def __init__(self):
        self.pending = []       # (tag, future)
        self.started = []
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        tag = kwargs["messages"][0]["content"]
        future = asyncio.get_running_loop().create_future()
        self.started.append(tag)
        self.pending.append((tag, future))
        return await future

    def finish(self, tag, outcome=None):
        for item in list(self.pending):
            if item[0] == tag:
                self.pending.remove(item)
                if isinstance(outcome, BaseException):
                    item[1].set_exception(outcome)
                else:
                    item[1].set_result(completion())


async def settle():
    for _ in range(30):
        await asyncio.sleep(0)


class LimiterTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        llm.reset_limiters()
        self.gate, self.clock = Gate(), Clock()
        self.tasks = {}

    def client(self, start=1, maximum=8, key=KEY, minimum=1):
        settings = Settings(model=PRO, llm_concurrency_start=start, llm_concurrency_max=maximum)
        settings.llm_concurrency_min = minimum
        return llm.LLMClient(base_url="http://g.invalid", api_key=key, settings=settings, client=self.gate,
                             sleep=self.clock.sleep, clock=self.clock)

    async def spawn(self, client, tag, **kwargs):
        self.tasks[tag] = asyncio.create_task(client.chat([{"role": "user", "content": tag}], **kwargs))
        await settle()

    async def finish(self, tag, outcome=None):
        self.gate.finish(tag, outcome)
        await settle()

    async def asyncTearDown(self):
        for task in self.tasks.values():
            task.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)

    async def test_shared_fifo_and_wait_stats(self):
        first, second = self.client(), self.client()
        self.assertIs(first.limiter, second.limiter)
        self.assertIsNot(first.limiter, self.client(key="another-key-000").limiter)
        self.assertNotIn(KEY, repr(llm._limiters))
        for tag, client in (("a", first), ("b", second), ("c", first), ("d", second)):
            await self.spawn(client, tag)
        self.assertEqual(self.gate.started, ["a"])
        self.clock.now = 7
        for tag in "abcd":
            await self.finish(tag)
        self.assertEqual(self.gate.started, list("abcd"))
        self.assertEqual(second.last_call["wait_sec"], 7)
        self.assertEqual(second.wait_sec, 14)
        self.assertEqual(first.limiter.in_flight, 0)

    async def test_cancelled_waiters_and_holder_release(self):
        client = self.client()
        for tag in "abcd":
            await self.spawn(client, tag)
        self.tasks["b"].cancel()        # head waiter
        self.tasks["a"].cancel()        # holder
        await settle()
        self.assertEqual(self.gate.started, ["a", "c"])
        await self.finish("c")
        self.assertEqual(self.gate.started, ["a", "c", "d"])
        await self.finish("d")
        self.assertEqual(client.limiter.in_flight, 0)

    async def test_cancel_during_pause(self):
        client = self.client()
        forever = asyncio.Event()

        async def stuck(_):
            await forever.wait()

        client._sleep = stuck
        client.limiter.on_rate_limit(0)
        await self.spawn(client, "a")
        self.assertEqual(self.gate.started, [])
        self.tasks["a"].cancel()
        await settle()
        client._sleep = self.clock.sleep
        await self.spawn(client, "b")
        self.assertEqual((self.gate.started, self.clock.now), (["b"], 3))

    async def test_queue_wait_respects_time_left(self):
        client = self.client()
        await self.spawn(client, "a")
        await self.spawn(client, "b", time_left=0.01)
        with self.assertRaises(llm.DeadlineExceeded):
            await asyncio.wait_for(self.tasks.pop("b"), 2)
        self.assertEqual(self.gate.started, ["a"])
        await self.spawn(client, "c")
        await self.finish("a")
        self.assertEqual(self.gate.started, ["a", "c"])

    async def test_floor_and_recovery_by_time(self):
        client = self.client(start=3, maximum=4, minimum=2)
        limiter = client.limiter
        for now in (100, 106, 112):
            limiter.on_rate_limit(now)
        self.assertEqual(limiter.limit, 2)
        for _ in range(100):
            limiter.on_success()
        self.assertEqual(limiter.limit, 2)          # successes alone do not raise it
        for now, limit in ((141, 2), (142, 3), (171, 3), (172, 4), (900, 4)):
            self.clock.now = max(now, limiter.paused_until)
            limiter.release(await limiter.acquire(self.clock, self.clock.sleep))
            self.assertEqual(limiter.limit, limit, now)

    async def test_default_floor_is_2(self):
        llm.reset_limiters()
        client, _, _ = make(completion())
        for now in (100, 106, 112):
            client.limiter.on_rate_limit(now)
        self.assertEqual(client.limiter.limit, 2)

    async def test_burst_is_one_event_then_single_probe(self):
        client = self.client(start=3)
        for tag in "abcde":
            await self.spawn(client, tag)
        self.assertEqual(self.gate.started, list("abc"))
        for tag in "abc":
            await self.finish(tag, status_error(429))
        # one escalation: a 3 s pause, one step down, and only one request probes the window
        self.assertEqual((self.clock.sleeps, client.limiter.limit, client.limiter.paused_until), ([3], 2, 3))
        self.assertEqual(self.gate.started, list("abcd"))
        await self.finish("d", status_error(429))       # still closed: that cost one request, not five
        self.assertEqual((self.clock.sleeps, self.gate.started), ([3, 4.5], list("abcde")))
        await self.finish("e")                          # open: the others go through together
        self.assertEqual(self.gate.started, list("abcdeab"))

    async def test_old_success_does_not_end_probing(self):
        client = self.client(start=3)
        for tag in "abcd":
            await self.spawn(client, tag)
        await self.finish("a", status_error(429))
        await self.finish("b")                          # sent before the window closed
        await self.spawn(client, "e")
        self.assertEqual(self.gate.started, list("abcd"))

    async def test_cancelled_or_failed_probe_passes_on(self):
        client = self.client(start=3)
        client.limiter.on_rate_limit(0)
        for tag in "abc":
            await self.spawn(client, tag)
        self.assertEqual(self.gate.started, ["a"])
        self.tasks["a"].cancel()
        await settle()
        self.assertEqual(self.gate.started, ["a", "b"])
        await self.finish("b", status_error(400))
        self.assertEqual(self.gate.started, ["a", "b", "c"])
        self.assertEqual(client.limiter.in_flight, 1)

    async def test_429_pauses_other_tasks(self):
        client = self.client(start=2)
        await self.spawn(client, "a")
        await self.spawn(client, "b")
        await self.spawn(client, "c")
        await self.finish("a", status_error(429))
        self.assertEqual((client.limiter.limit, self.gate.started), (1, ["a", "b"]))
        await self.finish("b")
        self.assertEqual((self.gate.started, self.clock.now), (["a", "b", "c"], 3))


class _Selector(selectors.DefaultSelector):
    loop = None

    def select(self, timeout=None):
        events = super().select(0)
        if not events and timeout and timeout > 0:
            self.loop.now += timeout
        elif not events and timeout is None:
            raise RuntimeError("deadlock: nothing scheduled")
        return events


class VirtualLoop(asyncio.SelectorEventLoop):
    """asyncio.sleep, asyncio timeouts and loop.time() all run on a fake clock."""

    def __init__(self):
        selector = _Selector()
        self.now = 1000.0
        super().__init__(selector)
        selector.loop = self

    def time(self):
        return self.now


class Scripted:
    """create() answers after `latency` with what `answer(seconds_since_start, tag, n)` returns."""

    def __init__(self, loop, answer, latency=0.5):
        self.loop, self.answer, self.latency = loop, answer, latency
        self.start = loop.time()
        self.timeouts = []
        self.n = 0
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self.n += 1
        n = self.n
        self.timeouts.append(kwargs["timeout"])
        outcome = self.answer(self.loop.time() - self.start, kwargs["messages"][0]["content"], n)
        if outcome == "hang":
            await asyncio.sleep(10_000)
        await asyncio.sleep(self.latency)
        if isinstance(outcome, BaseException):
            raise outcome
        return completion()


class VirtualTimeCase(unittest.TestCase):
    def setUp(self):
        llm.reset_limiters()
        self.loop = VirtualLoop()
        self.addCleanup(self.loop.close)

    def elapsed(self):
        return self.loop.time() - 1000.0

    def client(self, gateway, sleep=asyncio.sleep, **settings):
        settings.setdefault("model", PRO)
        return llm.LLMClient(base_url="b", api_key=KEY, settings=Settings(**settings), client=gateway,
                             sleep=sleep, clock=self.loop.time)

    def run_(self, coro):
        return self.loop.run_until_complete(coro)

    async def call(self, client, tag="x", **kwargs):
        try:
            await client.chat([{"role": "user", "content": tag}], **kwargs)
        except Exception as e:
            return e
        return "ok"


class OrphanWaiterTest(VirtualTimeCase):        # review a1
    def test_timed_out_waiter_removes_only_itself(self):
        def answer(t, tag, n):
            if tag == "429once" and n < 3:
                return status_error(429)
            return status_error(503) if tag == "503" else None

        gateway = Scripted(self.loop, answer, latency=0.2)

        async def late(delay):
            await asyncio.sleep(delay + 0.005)      # a busy event loop

        async def main():
            b = asyncio.create_task(self.call(self.client(gateway, late), "503", time_left=2.203))
            await asyncio.sleep(1)
            a = asyncio.create_task(self.call(self.client(gateway), "429once", time_left=540))
            await asyncio.sleep(10)
            self.assertEqual(len(self.client(gateway).limiter._queue), 0)
            later = [self.call(self.client(gateway), time_left=540) for _ in range(3)]
            return await asyncio.wait_for(asyncio.gather(a, b, *later), 600)

        a, b, *later = self.run_(main())
        self.assertIsInstance(b, llm.DeadlineExceeded)
        self.assertEqual([a, *later], ["ok"] * 4)


class StarveTest(VirtualTimeCase):              # review a2
    def steps(self, answer, **settings):
        """Model calls 10 s apart until one fails; 540 s in total."""
        client = self.client(Scripted(self.loop, answer), **settings)

        async def main():
            while True:
                result = await self.call(client, time_left=540 - self.elapsed())
                if result != "ok":
                    return result
                await asyncio.sleep(10)

        return self.run_(main())

    def test_429_to_the_end(self):
        e = self.steps(lambda t, tag, n: status_error(429))
        self.assertIsInstance(e, llm.DeadlineExceeded)
        self.assertEqual(type(e.gateway_error).__name__, "RateLimitError")

    def test_503_to_the_end(self):
        e = self.steps(lambda t, tag, n: status_error(503) if t > 500 else None)
        self.assertIsInstance(e, llm.DeadlineExceeded)
        self.assertEqual(type(e.gateway_error).__name__, "InternalServerError")

    def test_healthy_but_clipped(self):
        e = self.steps(lambda t, tag, n: "hang" if t > 500 else None)
        self.assertIsInstance(e, llm.DeadlineExceeded)
        self.assertIsNone(e.gateway_error)

    def test_starved_behind_another_task_pause(self):
        client = self.client(Scripted(self.loop, lambda t, tag, n: None))
        client.limiter.on_rate_limit(self.loop.time(), error=status_error(429))
        e = self.run_(self.call(client, time_left=2))
        self.assertIsInstance(e, llm.DeadlineExceeded)
        self.assertEqual(type(e.gateway_error).__name__, "RateLimitError")

    def test_408_409_425_are_transient(self):
        for status in (408, 409, 425):
            llm.reset_limiters()
            client = self.client(Scripted(self.loop, lambda t, tag, n: status_error(status) if n == 1 else None))
            self.assertEqual(self.run_(self.call(client)), "ok", status)
            llm.reset_limiters()
            client = self.client(Scripted(self.loop, lambda t, tag, n: status_error(status)),
                                 llm_retry_budget_sec=5)
            e = self.run_(self.call(client))
            self.assertEqual(type(e).__name__, "APIConnectionError", status)


class HungRequestTest(VirtualTimeCase):         # review a5
    def test_one_hung_request_does_not_stall_the_rest(self):
        gateway = Scripted(self.loop, lambda t, tag, n: "hang" if tag == "hang" else None, latency=2)
        limiter = self.client(gateway).limiter
        for k in range(3):
            limiter.on_rate_limit(self.loop.time() - 100 + 6 * k)
        self.assertEqual(limiter.limit, 2)

        async def main():
            hung = asyncio.create_task(self.call(self.client(gateway), "hang", time_left=540))
            await asyncio.sleep(0)
            others = await asyncio.gather(*[self.call(self.client(gateway), time_left=540) for _ in range(3)])
            done_at = self.elapsed()
            hung.cancel()
            return others, done_at

        others, done_at = self.run_(main())
        self.assertEqual(others, ["ok"] * 3)
        self.assertLess(done_at, 25)        # the hung probe is given up on as a probe after 15 s


class RetryBudgetTest(VirtualTimeCase):
    def test_full_timeout_allows_one_more_attempt_within_budget(self):
        gateway = Scripted(self.loop, lambda t, tag, n: "hang")
        e = self.run_(self.call(self.client(gateway)))
        self.assertEqual(type(e).__name__, "APIConnectionError")
        self.assertEqual(gateway.timeouts, [120, 60])     # floor, past the 150 s budget
        self.assertEqual(self.elapsed(), 182)

    def test_one_more_attempt_only_even_with_budget_left(self):
        gateway = Scripted(self.loop, lambda t, tag, n: "hang" if n == 1 else status_error(503))
        e = self.run_(self.call(self.client(gateway, llm_retry_budget_sec=1000), time_left=540))
        self.assertEqual(type(e).__name__, "InternalServerError")
        self.assertEqual(gateway.n, 2)

    def test_budget_overrun_is_bounded_by_the_retry_floor(self):
        gateway = Scripted(self.loop, lambda t, tag, n: status_error(503), latency=40)
        self.run_(self.call(self.client(gateway)))
        self.assertLessEqual(self.elapsed(), 150 + 60)

    def test_healthy_slow_answer_after_a_hang_is_not_cut(self):
        gateway = Scripted(self.loop, lambda t, tag, n: "hang" if n == 1 else None, latency=40)
        self.assertEqual(self.run_(self.call(self.client(gateway), time_left=540)), "ok")

    def test_retry_floor_never_passes_time_left(self):
        gateway = Scripted(self.loop, lambda t, tag, n: "hang")
        e = self.run_(self.call(self.client(gateway), time_left=150))
        self.assertIsInstance(e, llm.DeadlineExceeded)
        self.assertEqual(gateway.timeouts, [120, 28])
        self.assertEqual(self.elapsed(), 150)

    def test_retry_not_started_with_under_5_seconds(self):
        gateway = Scripted(self.loop, lambda t, tag, n: "hang")
        e = self.run_(self.call(self.client(gateway), time_left=126))     # 4 s left after the backoff
        self.assertIsInstance(e, llm.DeadlineExceeded)
        self.assertEqual(type(e.gateway_error).__name__, "APIConnectionError")
        self.assertEqual(gateway.timeouts, [120])


class WindowTest(VirtualTimeCase):              # review a3
    def test_closed_window_costs_few_requests(self):
        def answer(t, tag, n):
            return status_error(429) if t < 55 else None

        gateway = Scripted(self.loop, answer, latency=0.2)

        async def main():
            return await asyncio.gather(*[self.call(self.client(gateway), time_left=540) for _ in range(8)])

        self.assertEqual(self.run_(main()), ["ok"] * 8)
        self.assertLess(gateway.n, 8 + 14)      # first burst + one probe per pause, not one per task
        self.assertLess(self.elapsed(), 70)


class ByModel:
    """Answers by model name and time: `answers[model](t)` gives an exception to raise, or None for a reply."""

    def __init__(self, clock, **answers):
        self.clock, self.answers = clock, answers
        self.calls, self.times = [], []
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        self.times.append(self.clock())
        outcome = self.answers[kwargs["model"].rsplit("-", 1)[1]](self.clock())
        if isinstance(outcome, BaseException):
            raise outcome
        return completion()

    def models(self):
        return [call["model"] for call in self.calls]


def shut_out(t):
    return status_error(429, "Rate limit exceeded", "IDG_00000429")


def healthy(t):
    return None


class FallbackTest(unittest.IsolatedAsyncioTestCase):
    """`Settings.fallback_model`: the main model answers nothing but 429 while another one is fine."""

    def setUp(self):
        patcher = mock.patch.dict("os.environ")
        patcher.start()
        self.addCleanup(patcher.stop)
        llm.os.environ.pop(llm.MODELS_ENV, None)
        llm.reset_limiters()

    def client(self, clock=None, started_at=None, **answers):
        """A client on v-pro; settings may be mixed in with the answers per model (`pro=`, `swift=`, `flash=`)."""
        clock = clock or Clock()
        settings = {name: answers.pop(name) for name in list(answers) if name not in ("pro", "swift", "flash")}
        settings.setdefault("model", PRO)
        settings.setdefault("fallback_model", "v-swift")
        gateway = ByModel(clock, **{"pro": shut_out, "swift": healthy, "flash": healthy, **answers})
        client = llm.LLMClient(base_url="http://gateway.invalid/v1", api_key=KEY, settings=Settings(**settings),
                               client=gateway, sleep=clock.sleep, clock=clock, started_at=started_at)
        return client, gateway, clock

    async def test_switches_after_two_minutes_of_nothing_but_429(self):
        client, gateway, clock = self.client()
        clock.now = 30.0        # the task began 30 s before this call
        client._started_at = 0.0
        self.assertEqual((client.fallback_used, client.model), (False, PRO))
        response = await client.chat(MSGS, time_left=510)
        self.assertEqual(response.content, "ok")
        self.assertEqual(gateway.models()[-1], SWIFT)
        self.assertEqual(set(gateway.models()[:-1]), {PRO})
        self.assertGreater(len(gateway.calls), 10)
        # exactly at the mark, not at the next 429 after it, and the first request there waits for nothing
        self.assertEqual(gateway.times[-1], 150.0)
        self.assertEqual((client.fallback_used, client.fallback_from, client.fallback_to, client.model),
                         (True, PRO, SWIFT, SWIFT))
        self.assertEqual((client.fallback_at_sec, client.fallback_after_sec), (150.0, 120.0))
        self.assertEqual(client.last_call["fallback_to"], SWIFT)
        self.assertEqual(client.last_call["rate_limit_hits"], len(gateway.calls) - 1)
        # every later call goes there at once
        before = clock.now
        await client.chat(MSGS, time_left=300)
        self.assertEqual((gateway.models()[-1], clock.now), (SWIFT, before))
        self.assertNotIn("fallback_to", client.last_call)

    async def test_request_options_follow_the_model_family(self):
        client, gateway, _ = self.client()
        tools = [{"type": "function", "function": {"name": "f"}}]
        await client.chat(MSGS, tools=tools, tool_choice="required", time_left=540)
        first, last = gateway.calls[0], gateway.calls[-1]
        self.assertEqual((first["model"], first["reasoning_effort"]), (PRO, "medium"))
        self.assertNotIn("extra_body", first)
        self.assertEqual(last["model"], SWIFT)
        self.assertNotIn("reasoning_effort", last)      # V Pro only: V Swift takes the thinking switch
        self.assertEqual(last["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}})
        self.assertEqual({name: last[name] for name in ("messages", "tools", "tool_choice", "max_tokens")},
                         {name: first[name] for name in ("messages", "tools", "tool_choice", "max_tokens")})
        await client.chat(MSGS, reasoning_effort="low")
        self.assertEqual(gateway.calls[-1]["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})
        await client.chat(MSGS, reasoning_effort=None)
        self.assertNotIn("extra_body", gateway.calls[-1])

    async def test_the_time_counts_from_the_arrival_of_the_first_429(self):
        client, gateway, clock = self.client(fallback_after_sec=5.0)

        def pro(t):
            if len(gateway.calls) > 1:
                return None
            clock.now += 6      # a slow request, then the 429
            return shut_out(t)

        gateway.answers["pro"] = pro
        # 429 at 6 s, pause of 3 s, an answer at 9 s: shut out for 3 s, not for 9
        self.assertEqual((await client.chat(MSGS, time_left=100)).content, "ok")
        self.assertEqual((client.fallback_used, clock.now, gateway.models()), (False, 9.0, [PRO, PRO]))

    async def test_ordinary_rate_limiting_does_not_switch(self):
        # 100 s of 429s, an answer, and again: neither call was shut out for the two minutes
        open_at = [100.0]
        client, gateway, clock = self.client(pro=lambda t: shut_out(t) if t < open_at[0] else None)
        await client.chat(MSGS, time_left=540)
        self.assertGreaterEqual(clock.now, 100.0)
        open_at[0] = clock.now + 100.0
        await client.chat(MSGS, time_left=400)
        self.assertGreaterEqual(clock.now, 200.0)
        self.assertFalse(client.fallback_used)
        self.assertEqual(set(gateway.models()), {PRO})
        self.assertEqual((client.model, client.fallback_at_sec), (PRO, None))

    async def test_another_kind_of_answer_restarts_the_two_minutes(self):
        said_503 = []

        def pro(t):
            if 90 <= t and not said_503:
                said_503.append(t)
                return status_error(503)
            return shut_out(t) if t < 190 else None

        client, gateway, clock = self.client(pro=pro)
        await client.chat(MSGS, time_left=540)
        self.assertTrue(said_503)
        self.assertGreaterEqual(clock.now, 190.0)
        self.assertFalse(client.fallback_used)

    async def test_at_most_once(self):
        client, gateway, clock = self.client(swift=lambda t: shut_out(t) if t < 400 else None)
        await client.chat(MSGS, time_left=540)
        self.assertGreaterEqual(clock.now, 400.0)
        switch = gateway.models().index(SWIFT)
        self.assertEqual(set(gateway.models()[switch:]), {SWIFT})     # 280 s of 429s there: no way back, no third model
        self.assertGreater(len(gateway.calls) - switch, 10)
        self.assertEqual((client.fallback_to, client.fallback_at_sec), (SWIFT, 120.0))
        gateway.answers["swift"] = lambda t: shut_out(t) if t < 700 else None
        await client.chat(MSGS, time_left=540)
        self.assertEqual(set(gateway.models()[switch:]), {SWIFT})
        self.assertEqual((client.fallback_to, client.fallback_at_sec), (SWIFT, 120.0))

    async def test_off_without_a_fallback_or_when_it_is_the_main_model(self):
        for wanted in ("", "  ", "v-pro", PRO):
            with self.subTest(fallback_model=wanted):
                llm.reset_limiters()
                client, gateway, clock = self.client(fallback_model=wanted)
                with self.assertRaises(llm.DeadlineExceeded) as caught:
                    await client.chat(MSGS, time_left=540)
                self.assertEqual(type(caught.exception.gateway_error).__name__, "RateLimitError")
                self.assertEqual(set(gateway.models()), {PRO})
                self.assertFalse(client.fallback_used)
                self.assertNotIn("fallback_to", client.last_call)

    async def test_main_model_named_like_the_fallback_is_off(self):
        client, gateway, _ = self.client(model=SWIFT, swift=shut_out)
        with self.assertRaises(llm.DeadlineExceeded):
            await client.chat(MSGS, time_left=300)
        self.assertEqual(set(gateway.models()), {SWIFT})
        self.assertFalse(client.fallback_used)

    async def test_fallback_name_is_resolved_like_the_other_model_names(self):
        llm.os.environ[llm.MODELS_ENV] = f"{PRO},other-prefix/v-flash"
        answers = []
        client, gateway, _ = self.client(fallback_model="v-flash")
        gateway.answers["flash"] = lambda t: answers.append(t)
        await client.chat(MSGS, time_left=540)
        self.assertEqual(client.fallback_to, "other-prefix/v-flash")
        self.assertEqual(gateway.models()[-1], "other-prefix/v-flash")
        self.assertEqual(gateway.calls[-1]["extra_body"], {"chat_template_kwargs": {"enable_thinking": True}})

    async def outcome(self, time_left, **settings):
        llm.reset_limiters()
        client, gateway, clock = self.client(swift=shut_out, **settings)
        try:
            await client.chat(MSGS, time_left=time_left)
        except Exception as e:
            return e, client, gateway, clock
        self.fail("did not raise")

    async def test_fallback_shut_out_too_ends_as_without_one(self):
        for time_left in (540, 200, None):
            with self.subTest(time_left=time_left):
                plain, _, _, plain_clock = await self.outcome(time_left, fallback_model="")
                error, client, gateway, clock = await self.outcome(time_left)
                self.assertEqual(client.fallback_used, True)
                self.assertIs(type(error), type(plain))
                self.assertEqual(str(error), str(plain))
                if time_left is None:       # the 300 s cap on 429 waiting is for the whole call, not per model
                    self.assertEqual(type(error).__name__, "RateLimitError")
                    self.assertTrue(280 <= clock.now <= 300, clock.now)
                else:
                    self.assertIsInstance(error, llm.DeadlineExceeded)
                    self.assertEqual(type(error.gateway_error).__name__, "RateLimitError")
                    self.assertTrue(time_left - 10 <= clock.now <= time_left, clock.now)
                self.assertAlmostEqual(clock.now, plain_clock.now, delta=10)
                self.assertIn(SWIFT, gateway.models())
                self.assertNotIn(KEY, str(error))

    async def test_side_calls_never_switch_and_follow_the_switch(self):
        client, gateway, clock = self.client()
        # a side call names its model: two minutes of 429s on it are its own business
        for model in (PRO, FLASH):
            gateway.answers["flash"] = shut_out
            with self.assertRaises(llm.DeadlineExceeded):
                await client.chat(MSGS, model=model, time_left=200)
            self.assertFalse(client.fallback_used)
            self.assertNotIn(SWIFT, gateway.models())
        gateway.answers["flash"] = healthy
        await client.chat(MSGS, time_left=300)
        self.assertTrue(client.fallback_used)
        # after the switch a side call that asks for the main model goes where the main calls go; others stay
        for model, sent in ((PRO, SWIFT), (FLASH, FLASH), (SWIFT, SWIFT)):
            await client.chat(MSGS, model=model, reasoning_effort="low", max_tokens=2000, time_left=30)
            self.assertEqual((gateway.calls[-1]["model"], gateway.calls[-1]["max_tokens"]), (sent, 2000))
            self.assertEqual(gateway.calls[-1]["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})

    async def test_limiters_after_the_switch(self):
        client, gateway, clock = self.client()
        other, other_gateway, _ = self.client(clock=clock)      # another task of this process, same key
        self.assertIs(client.limiter, other.limiter)
        await client.chat(MSGS, time_left=540)
        # the common limiter still says what is true of the main model, for the tasks that still ask for it
        self.assertTrue(client.limiter.closed)
        self.assertIs(client._limiter_for(PRO), other.limiter)
        self.assertIs(other._limiter_for(SWIFT), other.limiter)      # not switched: as before
        swift = client._limiter_for(SWIFT)
        self.assertIsNot(swift, client.limiter)
        self.assertEqual((swift.closed, swift.in_flight, swift.paused_until), (False, 0, float("-inf")))
        self.assertNotIn(KEY, repr(llm._limiters))
        # the other task asks the main model once, then shares the fallback's limiter and its 429s
        started = clock.now
        await other.chat(MSGS, time_left=540)
        self.assertEqual(other_gateway.models(), [PRO, SWIFT])
        self.assertLessEqual(clock.now - started, 10)       # the pause of the main model's limiter, no more
        self.assertIs(other._limiter_for(SWIFT), swift)
        gateway.answers["swift"] = lambda t: shut_out(t) if t < clock_mark[0] else None
        clock_mark = [clock.now + 20]
        await client.chat(MSGS, time_left=200)
        self.assertGreaterEqual(clock.now, clock_mark[0])
        self.assertEqual(swift.closed, False)

    async def test_zero_seconds_switches_at_the_first_429(self):
        client, gateway, clock = self.client(fallback_after_sec=0)
        await client.chat(MSGS, time_left=100)
        self.assertEqual((gateway.models(), clock.now), ([PRO, SWIFT], 0.0))

    # -- what the process knows about the main model

    async def test_a_later_task_switches_at_its_first_429_while_the_outage_lasts(self):
        first, _, clock = self.client()
        await first.chat(MSGS, time_left=540)
        self.assertEqual(first.fallback_at_sec, 120.0)
        for _ in range(3):      # hours later it is the same
            clock.now += 3000
            later, gateway, _ = self.client(clock=clock, started_at=clock.now)
            await later.chat(MSGS, time_left=540)
            self.assertEqual(gateway.models(), [PRO, SWIFT])        # recovery would have been noticed: it was asked
            self.assertEqual((later.fallback_used, later.fallback_at_sec, later.fallback_after_sec), (True, 0.0, 0.0))
            self.assertEqual(later.last_call["rate_limit_hits"], 1)

    async def test_a_recovered_main_model_is_kept_and_the_memory_cleared(self):
        first, _, clock = self.client()
        await first.chat(MSGS, time_left=540)
        self.assertTrue(first._state(PRO).shut_out)
        clock.now += 600
        second, gateway, _ = self.client(clock=clock, pro=healthy)
        await second.chat(MSGS, time_left=540)
        self.assertEqual((gateway.models(), second.fallback_used, second.model), ([PRO], False, PRO))
        self.assertFalse(first._state(PRO).shut_out)
        self.assertEqual(first.model, SWIFT)        # the task that left stays where it is
        # a 429 after that is ordinary rate limiting again, for this task and for new ones
        for client in (second, self.client(clock=clock)[0]):
            gateway = client._client
            open_at = clock.now + 60
            gateway.answers["pro"] = lambda t: shut_out(t) if t < open_at else None
            await client.chat(MSGS, time_left=540)
            self.assertGreaterEqual(clock.now, open_at)
            self.assertEqual((client.fallback_used, set(gateway.models())), (False, {PRO}))

    async def test_a_later_outage_is_found_again_the_slow_way(self):
        first, _, clock = self.client()
        await first.chat(MSGS, time_left=540)
        second, _, _ = self.client(clock=clock, pro=healthy)
        await second.chat(MSGS, time_left=540)
        third, gateway, _ = self.client(clock=clock, started_at=clock.now)
        await third.chat(MSGS, time_left=540)
        self.assertEqual(third.fallback_at_sec, 120.0)      # from its first 429: the last reply was just before
        self.assertGreater(len(gateway.calls), 10)

    # -- a fallback model that refuses the request

    async def refused(self, status, time_left=540):
        llm.reset_limiters()
        client, gateway, clock = self.client(swift=lambda t: status_error(status, "model not found"))
        with self.assertRaises(Exception) as caught:
            await client.chat(MSGS, time_left=time_left)
        return caught.exception, client, gateway, clock

    async def test_a_refusing_fallback_is_given_up_and_the_call_ends_as_without_one(self):
        for time_left in (540, None):
            plain, _, _, plain_clock = await self.outcome(time_left, fallback_model="")
            for status in (401, 403, 404, 400, 422):
                with self.subTest(status=status, time_left=time_left):
                    error, client, gateway, clock = await self.refused(status, time_left)
                    self.assertIs(type(error), type(plain))     # not LLMRequestError: that would end the trial for good
                    self.assertEqual(str(error), str(plain))
                    self.assertEqual(type(getattr(error, "gateway_error", error)).__name__, "RateLimitError")
                    self.assertAlmostEqual(clock.now, plain_clock.now, delta=10)
                    self.assertEqual(gateway.models().count(SWIFT), 1)
                    self.assertEqual(gateway.models()[-1], PRO)
                    self.assertGreater(len(gateway.calls) - gateway.models().index(SWIFT), 10)     # kept waiting
                    self.assertEqual((client.fallback_used, client.model, client.fallback_to, client.fallback_at_sec),
                                     (False, PRO, "", None))
                    self.assertEqual(client.fallback_refused, {"model": SWIFT, "status": status, "at_sec": 120.0})
                    self.assertNotIn("fallback_to", client.last_call)
                    # the next call, and the next task, do not try it again; side calls go where they asked
                    other, other_gateway, _ = self.client(clock=clock)
                    for later, sent in ((client, gateway), (other, other_gateway)):
                        with self.assertRaises(llm.DeadlineExceeded):
                            await later.chat(MSGS, time_left=200)
                        self.assertEqual(sent.models().count(SWIFT), 1 if sent is gateway else 0)
                        self.assertFalse(later.fallback_used)
                    gateway.answers["pro"] = healthy
                    await client.chat(MSGS, model=PRO)
                    self.assertEqual(gateway.models()[-1], PRO)

    async def test_main_model_back_after_the_refusal(self):
        llm.reset_limiters()
        client, gateway, clock = self.client(swift=lambda t: status_error(404), pro=lambda t: shut_out(t) if t < 200 else None)
        self.assertEqual((await client.chat(MSGS, time_left=540)).content, "ok")
        self.assertEqual((gateway.models().count(SWIFT), gateway.models()[-1], client.model), (1, PRO, PRO))

    async def test_a_rejection_once_the_fallback_has_answered_is_an_ordinary_one(self):
        client, gateway, _ = self.client()
        await client.chat(MSGS, time_left=540)
        gateway.answers["swift"] = lambda t: status_error(400, "maximum context length exceeded")
        with self.assertRaises(LLMRequestError) as caught:
            await client.chat(MSGS, time_left=300)
        self.assertTrue(caught.exception.context_overflow)
        self.assertEqual((client.fallback_used, client.model, client.fallback_refused), (True, SWIFT, None))

    async def test_429_then_a_refusal_before_any_answer_is_given_up_too(self):
        answers = iter([shut_out(0), shut_out(0), status_error(404)])
        client, gateway, _ = self.client(swift=lambda t: next(answers))
        with self.assertRaises(llm.DeadlineExceeded) as caught:
            await client.chat(MSGS, time_left=540)
        self.assertEqual(type(caught.exception.gateway_error).__name__, "RateLimitError")
        self.assertEqual((gateway.models().count(SWIFT), client.fallback_used), (3, False))


class Quota:
    """The reviewer's gateway: a sliding window of 60K tokens and 20 requests per minute and model, every request
    `tokens` large and answered after `latency`. Healthy, and with enough tasks never free."""

    def __init__(self, loop, tokens, latency=20.0, dead=()):
        self.loop, self.tokens, self.latency, self.dead = loop, tokens, latency, dead
        self.window, self.count = {}, {}
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        model, now = kwargs["model"], self.loop.time()
        window = self.window[model] = [t for t in self.window.get(model, []) if t > now - 60]
        await asyncio.sleep(0.2)
        if model in self.dead or (len(window) + 1) * self.tokens > 60000 or len(window) + 1 > 20:
            self.count[model, 429] = self.count.get((model, 429), 0) + 1
            raise status_error(429)
        window.append(now)
        self.count[model, 200] = self.count.get((model, 200), 0) + 1
        await asyncio.sleep(self.latency)
        return completion()


class FallbackUnderLoadTest(VirtualTimeCase):
    """Review 2, item 1: a call collecting 429s for two minutes is not a model that is shut out."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict("os.environ")
        patcher.start()
        self.addCleanup(patcher.stop)
        llm.os.environ.pop(llm.MODELS_ENV, None)

    def tasks(self, n, gateway, fallback="v-swift", tool_sec=5.0):
        """`n` tasks of 540 s: a model call, then tools, again. Returns the clients and their step counts."""
        start = self.loop.time()
        clients = [llm.LLMClient(base_url="b", api_key=KEY, settings=Settings(model=PRO, fallback_model=fallback),
                                 client=gateway, clock=self.loop.time, started_at=start) for _ in range(n)]
        steps = [0] * n

        async def task(i):
            await asyncio.sleep(i * 0.5)
            while self.loop.time() - start < 540:
                if await self.call(clients[i], time_left=540 - (self.loop.time() - start)) != "ok":
                    break
                steps[i] += 1
                await asyncio.sleep(tool_sec)

        async def main():
            await asyncio.gather(*(task(i) for i in range(n)))

        self.run_(main())
        return clients, steps

    def test_a_healthy_saturated_model_is_never_left(self):
        for n, tokens in ((8, 20000), (8, 12000), (5, 20000), (3, 20000)):
            with self.subTest(n=n, tokens=tokens):
                llm.reset_limiters()
                gateway = Quota(self.loop, tokens)
                clients, steps = self.tasks(n, gateway)
                self.assertEqual([client.fallback_used for client in clients], [False] * n)
                self.assertNotIn((SWIFT, 200), gateway.count)
                self.assertGreater(gateway.count[PRO, 429], 20)     # it was saturated: this is what used to switch
                # some call did wait past the two minutes, and the setting changed nothing about the run
                llm.reset_limiters()
                plain = Quota(self.loop, tokens)
                _, plain_steps = self.tasks(n, plain, fallback="")
                # (which task gets which turn may differ: a waiter that wakes at its mark sees a raised limit sooner)
                self.assertEqual((sum(steps), gateway.count), (sum(plain_steps), plain.count))
                if (n, tokens) == (8, 20000):       # here calls did wait far past the two minutes
                    self.assertLessEqual(min(steps), 2, steps)

    def test_a_model_that_answers_nobody_is_left_by_all(self):
        gateway = Quota(self.loop, 5000, dead=(PRO,))
        clients, steps = self.tasks(8, gateway)
        times = sorted(client.fallback_at_sec for client in clients)
        self.assertEqual({client.fallback_to for client in clients}, {SWIFT})
        # the first after its two minutes; the others at their next 429 or, queued, at their own mark
        self.assertTrue(120 <= times[0] <= 125 and times[-1] <= 150, times)
        self.assertGreater(min(steps), 0)
        self.assertNotIn((PRO, 200), gateway.count)

    def test_replies_to_other_tasks_hold_a_starved_call_on_the_main_model(self):
        # One task gets nothing but 429s; another is answered now and then, the last time at about 200 s.
        class Gateway(Scripted):
            async def create(self, **kwargs):
                self.models.append((kwargs["messages"][0]["content"], kwargs["model"]))
                await asyncio.sleep(self.latency)
                if kwargs["messages"][0]["content"] == "starved" and kwargs["model"] == PRO:
                    raise status_error(429)
                return completion()

        gateway = Gateway(self.loop, None, latency=0.2)
        gateway.models = []
        starved = self.client(gateway, fallback_model="v-swift")
        lucky = self.client(gateway, fallback_model="v-swift")
        answered = []

        async def other():
            while self.elapsed() < 200:
                if await self.call(lucky, "lucky", time_left=500) == "ok":
                    answered.append(self.elapsed())
                await asyncio.sleep(50)

        async def main():
            return (await asyncio.gather(self.call(starved, "starved", time_left=540), other()))[0]

        with mock.patch.dict("os.environ"):
            self.assertEqual(self.run_(main()), "ok")
        self.assertGreaterEqual(len(answered), 3)
        self.assertFalse(lucky.fallback_used)
        self.assertTrue(starved.fallback_used)
        at = starved.fallback_at_sec
        self.assertTrue(answered[-1] + 120 <= at <= answered[-1] + 135, (answered, at))
        self.assertGreater(at, 300)


class FallbackQueueTest(VirtualTimeCase):
    def test_tasks_queued_behind_each_other_all_switch_on_time(self):
        # Shut out, the common limiter lets one probe through per pause: a task's own next 429 can be far away.
        class Gateway(Scripted):
            async def create(self, **kwargs):
                self.models.append(kwargs["model"])
                await asyncio.sleep(self.latency)
                if kwargs["model"] == PRO:
                    raise status_error(429)
                return completion()

        gateway = Gateway(self.loop, None, latency=0.2)
        gateway.models = []
        clients = [self.client(gateway, fallback_model="v-swift") for _ in range(6)]

        async def main():
            return await asyncio.gather(*(self.call(client, time_left=540) for client in clients))

        with mock.patch.dict("os.environ"):
            llm.os.environ.pop(llm.MODELS_ENV, None)
            results = self.run_(main())
        self.assertEqual(results, ["ok"] * 6)
        # Each counts from its own first 429, which the last in line got after the others' probes; with one
        # attempt per pause of 10 s the sixth would otherwise wait for its turn past 120 s as well.
        times = sorted(client.fallback_at_sec for client in clients)
        self.assertTrue(120 <= times[0] <= 121 and times[-1] <= 140, times)
        self.assertEqual({client.fallback_to for client in clients}, {SWIFT})
        self.assertEqual(gateway.models.count(PRO) + 6, len(gateway.models))
        self.assertLess(self.elapsed(), 141)


class SanitiseTest(unittest.IsolatedAsyncioTestCase):
    async def test_surrogates_from_the_gateway(self):
        message = {"role": "assistant", "content": "a\ud800b \ud83d\ude00", "reasoning_content": "\udc00",
                   "tool_calls": [{"id": "a", "type": "function",
                                   "function": {"name": "sh", "arguments": '{"c": "x\udfff", "d": "\\ud800"}'}}]}
        raw = ChatCompletion.model_construct(id="i", model=PRO, usage=None, choices=[
            types.SimpleNamespace(
                finish_reason="stop", message=types.SimpleNamespace(
                    content=message["content"], reasoning_content=message["reasoning_content"],
                    tool_calls=[types.SimpleNamespace(
                        id="a", function=types.SimpleNamespace(
                            **message["tool_calls"][0]["function"]))]))])
        client, _, _ = make(raw)
        r = await client.chat(MSGS)
        self.assertEqual((r.content, r.reasoning), ("a\ufffdb \U0001F600", "\ufffd"))
        self.assertEqual(r.tool_calls[0].arguments, {"c": "x\ufffd", "d": "\ufffd"})
        for value in (r.message, r.tool_calls[0].arguments, r.tool_calls[0].raw_arguments,
                      json.loads(r.message["tool_calls"][0]["function"]["arguments"])):
            json.dumps(value, ensure_ascii=False).encode("utf-8")


class StatsTest(unittest.IsolatedAsyncioTestCase):
    async def test_counts(self):
        client, _, _ = make(status_error(429), status_error(503), completion(), request_sec=1)
        await client.chat(MSGS)
        # 1 s request, 3 s pause (1..4), 1 s request, 2 s backoff, 1 s request
        self.assertEqual(client.last_call, {"rate_limit_hits": 1, "wait_sec": 5, "retries": 2,
                                            "attempts": 3, "duration_sec": 8})
        await client.chat(MSGS)
        self.assertEqual(client.last_call, {"rate_limit_hits": 0, "wait_sec": 0, "retries": 0,
                                            "attempts": 1, "duration_sec": 1})
        self.assertEqual((client.rate_limit_hits, client.wait_sec, client.retries), (1, 5, 2))

    async def test_updated_on_failure(self):
        client, _, _ = make(status_error(400))
        with self.assertRaises(LLMRequestError):
            await client.chat(MSGS)
        self.assertEqual(client.last_call["attempts"], 1)


class Http500Test(unittest.IsolatedAsyncioTestCase):
    async def test_request_problem_raises_at_once(self):
        for message in ("Invalid parameter: top_q", "unsupported value for reasoning_effort",
                        "litellm.UnsupportedParamsError: x", "1 validation error for Request",
                        "bad JSON schema in tools", "Tham số không hợp lệ", "parameter 'n' is not supported"):
            client, fake, _ = make(status_error(500, message))
            with self.assertRaises(LLMRequestError) as ctx:
                await client.chat(MSGS)
            self.assertEqual((ctx.exception.status, len(fake.calls)), (500, 1), message)

    async def test_other_500_retried(self):
        for message in ("Internal server error", "invalid response from upstream model",
                        "Unknown error while handling request", "invalid response for request"):
            client, fake, _ = make(status_error(500, message, code="internal_error"), completion())
            await client.chat(MSGS)
            self.assertEqual(len(fake.calls), 2)


class ArgumentsAndReasoningTest(unittest.IsolatedAsyncioTestCase):
    async def test_blank_arguments(self):
        client, _, _ = make(completion(None, tool_calls=[("a", "finish", ""), ("b", "finish", " \n ")]))
        r = await client.chat(MSGS)
        self.assertEqual([c.arguments for c in r.tool_calls], [{}, {}])
        self.assertEqual([c.raw_arguments for c in r.tool_calls], ["", " \n "])
        self.assertEqual([c["function"]["arguments"] for c in r.message["tool_calls"]], ["{}", "{}"])

    async def test_thinking_switch(self):
        for effort, enabled in (("low", False), ("medium", True), ("xhigh", True)):
            client, fake, _ = make(completion(), model=FLASH)
            await client.chat(MSGS, reasoning_effort=effort)
            self.assertEqual(fake.calls[0]["extra_body"], {"chat_template_kwargs": {"enable_thinking": enabled}})

    async def test_pro_effort_validated(self):
        for effort, sent in (("low", "low"), ("xhigh", "xhigh"), ("high", "medium"), ("minimal", "medium")):
            client, fake, _ = make(completion())
            await client.chat(MSGS, reasoning_effort=effort)
            self.assertEqual(fake.calls[0]["reasoning_effort"], sent)


class RequestErrorTest(unittest.IsolatedAsyncioTestCase):
    async def fail_with(self, error):
        client, fake, clock = make(error)
        with self.assertRaises(LLMRequestError) as ctx:
            await client.chat(MSGS)
        self.assertEqual((len(fake.calls), clock.sleeps), (1, []))
        return ctx.exception

    async def test_4xx_not_retried(self):
        for status in (400, 401, 403, 404, 422):
            e = await self.fail_with(status_error(status, code="invalid_request"))
            self.assertEqual((e.status, e.context_overflow), (status, False))

    async def test_context_overflow(self):
        e = await self.fail_with(status_error(400, "bad input", code="bad_request"))
        self.assertEqual((e.context_overflow, e.status, e.code), (False, 400, "bad_request"))
        for message in ("This model's maximum context length is 65536 tokens",
                        "Đầu vào vượt giới hạn ngữ cảnh", "token length exceeded"):
            self.assertTrue((await self.fail_with(status_error(400, message))).context_overflow, message)
        self.assertFalse((await self.fail_with(status_error(400, "missing field max_tokens"))).context_overflow)
        self.assertFalse((await self.fail_with(status_error(422, "context length"))).context_overflow)

    async def test_key_never_leaks(self):
        e = await self.fail_with(status_error(400, f"Virtual key not found: {KEY}"))
        self.assertNotIn(KEY, str(e))
        self.assertTrue(e.__suppress_context__)
        for status in (429, 503):
            client, _, _ = make(status_error(status, f"key {KEY}"), llm_retry_budget_sec=1)
            with self.assertRaises(openai.APIStatusError) as ctx:
                await client.chat(MSGS)
            self.assertNotIn(KEY, f"{ctx.exception} {ctx.exception.body} {ctx.exception.args}")


if __name__ == "__main__":
    unittest.main()

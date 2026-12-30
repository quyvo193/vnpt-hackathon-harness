import asyncio
import os
import types
import unittest
from unittest import mock

import httpx2
import openai
from openai.types.chat import ChatCompletion

from vharness import llm, reader
from vharness.contracts import LLMResponse, Settings

PRO = "vnptai-hackathon-2026/v-pro"
SWIFT = "vnptai-hackathon-2026/v-swift"
IMAGE = "data:image/png;base64,AAAA"
OTHER = "data:image/jpeg;base64,BBBB"
LABEL = "/app/files/PO-2100.pdf[0] crop=[0,180,1275,150]"
MAIN_STATS = {"rate_limit_hits": 0, "wait_sec": 0.0, "retries": 0, "attempts": 1, "duration_sec": 9.0}


def reply(content="Số: PO-2100\nĐộ chắc: cao", *, reasoning=None, finish_reason="stop"):
    return LLMResponse(id="r", model=SWIFT, content=content, reasoning=reasoning, tool_calls=[],
                       finish_reason=finish_reason, prompt_tokens=2000, completion_tokens=300,
                       message={"role": "assistant", "content": content})


class FakeLLM:
    """Replays outcomes; the last one repeats. An outcome may be a reply, an exception or "hang"."""

    def __init__(self, *outcomes):
        self.outcomes = list(outcomes) or [reply()]
        self.calls = []
        self.last_call = MAIN_STATS
        self.gate = None        # set to an asyncio.Event to hold every call until it is set

    async def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        try:
            if self.gate is not None:
                await self.gate.wait()
            if outcome == "hang":
                await asyncio.Event().wait()
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        finally:
            self.last_call = {"attempts": 1, "side_call": len(self.calls)}


def make(*outcomes, **settings):
    settings.setdefault("model", PRO)
    fake = FakeLLM(*outcomes)
    return reader.Reader(fake, types.SimpleNamespace(**settings)), fake


async def settle():
    for _ in range(30):
        await asyncio.sleep(0)


class ReadTest(unittest.IsolatedAsyncioTestCase):
    async def test_returns_trimmed_transcript(self):
        r, fake = make(reply("\n  Số: PO-2100\nĐộ chắc: cao \n"))
        self.assertEqual(await r.read(IMAGE, label=LABEL, time_left=500), "Số: PO-2100\nĐộ chắc: cao")
        self.assertEqual(r.stats(), {"calls": 1, "cache_hits": 0, "failures": 0, "skipped_late": 0})

    async def test_message_shape(self):
        r, fake = make()
        await r.read(IMAGE, label=LABEL, time_left=500)
        system, user = fake.calls[0]["messages"]
        self.assertEqual(system, {"role": "system", "content": reader.TRANSCRIBE_PROMPT})
        self.assertEqual(user["role"], "user")
        text, image = user["content"]
        self.assertEqual(image, {"type": "image_url", "image_url": {"url": IMAGE}})
        self.assertEqual(text["type"], "text")
        self.assertIn(LABEL, text["text"])
        self.assertNotIn("tools", fake.calls[0])

    async def test_prompt_asks_for_what_matters(self):
        for marker in ("TOÀN BỘ", " | ", "[?]", "[3?8]", "[không đọc được]", "(viết tay)", "(bị gạch)", "(dấu:",
                       "(chữ ký)", "bằng chữ", "số 0 đứng đầu", "Độ chắc: cao|vừa|thấp"):
            self.assertIn(marker, reader.TRANSCRIBE_PROMPT, marker)

    async def test_call_parameters_and_defaults_when_settings_lack_the_fields(self):
        r, fake = make()        # a settings object with only `model`
        await r.read(IMAGE, label=LABEL, time_left=500)
        call = fake.calls[0]
        self.assertEqual((call["model"], call["reasoning_effort"], call["max_tokens"], call["time_left"]),
                         (PRO, "low", 2000, 30.0))
        r, fake = make(transcribe_max_tokens=900, transcribe_effort=None, transcribe_timeout_sec=30,
                       transcribe_model=SWIFT)
        await r.read(IMAGE, label=LABEL, time_left=500)
        call = fake.calls[0]
        self.assertEqual((call["model"], call["reasoning_effort"], call["max_tokens"], call["time_left"]),
                         (SWIFT, None, 900, 30))

    async def test_works_with_current_settings_dataclass(self):
        fake = FakeLLM()
        r = reader.Reader(fake, Settings(model=PRO))
        self.assertIsNotNone(await r.read(IMAGE, label=LABEL, time_left=500))
        self.assertEqual(fake.calls[0]["model"], PRO)

    async def test_late_in_the_task_no_call(self):
        r, fake = make()
        self.assertIsNone(await r.read(IMAGE, label=LABEL, time_left=149))
        self.assertEqual((fake.calls, r.skipped_late, r.calls, r.failures), ([], 1, 0, 0))
        self.assertIsNotNone(await r.read(IMAGE, label=LABEL, time_left=150))
        r, fake = make(transcribe_min_time_left_sec=0)      # the margin before the deadline still applies
        self.assertIsNone(await r.read(IMAGE, label=LABEL, time_left=20))
        self.assertEqual((fake.calls, r.skipped_late), ([], 1))

    async def test_timeout_shrinks_near_the_deadline(self):
        r, fake = make(transcribe_min_time_left_sec=0)
        await r.read(IMAGE, label=LABEL, time_left=50)
        self.assertEqual(fake.calls[0]["time_left"], 30)

    async def test_exception_is_counted_not_raised(self):
        for error in (RuntimeError("boom"), llm.DeadlineExceeded("late"), llm.APIConnectionError("x"),
                      KeyError("k")):
            r, fake = make(error)
            self.assertIsNone(await r.read(IMAGE, label=LABEL, time_left=500))
            self.assertEqual((r.calls, r.failures), (1, 1))

    async def test_timeout_is_counted_not_raised(self):
        r, fake = make("hang", transcribe_timeout_sec=0.01)
        self.assertIsNone(await asyncio.wait_for(r.read(IMAGE, label=LABEL, time_left=500), 2))
        self.assertEqual((r.calls, r.failures), (1, 1))

    async def test_cancelled_propagates(self):
        r, fake = make(asyncio.CancelledError())
        with self.assertRaises(asyncio.CancelledError):
            await r.read(IMAGE, label=LABEL, time_left=500)
        r, fake = make("hang")
        task = asyncio.create_task(r.read(IMAGE, label=LABEL, time_left=500))
        await settle()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(r._pending, {})
        fake.outcomes = [reply()]       # nothing was cached: the next read calls again
        self.assertIsNotNone(await r.read(IMAGE, label=LABEL, time_left=500))
        self.assertEqual(len(fake.calls), 2)

    async def test_empty_answer_is_a_failure(self):
        for response in (reply(None), reply(""), reply(" \n "), reply(None, reasoning="Số: PO-2100"),
                         reply("", reasoning="Số: PO-2100", finish_reason="length")):
            r, fake = make(response)
            self.assertIsNone(await r.read(IMAGE, label=LABEL, time_left=500))
            self.assertEqual(r.failures, 1)

    async def test_cut_answer_gets_a_notice(self):
        r, fake = make(reply("STT | Tên hàng\n1 | Giấy A4", finish_reason="length"))
        text = await r.read(IMAGE, label=LABEL, time_left=500)
        self.assertEqual(text, "STT | Tên hàng\n1 | Giấy A4\n" + reader.CUT_NOTICE)
        self.assertIn("crop", reader.CUT_NOTICE)
        r, fake = make(reply("đủ"))
        self.assertEqual(await r.read(IMAGE, label=LABEL, time_left=500), "đủ")


class CacheTest(unittest.IsolatedAsyncioTestCase):
    async def test_second_read_makes_no_call(self):
        r, fake = make(reply("một"), reply("hai"))
        first = await r.read(IMAGE, label=LABEL, time_left=500)
        # a hit costs nothing, so it is served even late in the task and under another label
        second = await r.read(IMAGE, label="khác", time_left=10)
        self.assertEqual((first, second, len(fake.calls)), ("một", "một", 1))
        self.assertEqual((r.calls, r.cache_hits, r.skipped_late), (1, 1, 0))
        self.assertEqual(await r.read(OTHER, label=LABEL, time_left=500), "hai")
        self.assertEqual(len(fake.calls), 2)

    async def test_concurrent_reads_share_one_call(self):
        r, fake = make(reply("một"), reply("hai"))
        fake.gate = asyncio.Event()
        tasks = [asyncio.create_task(r.read(IMAGE, label=LABEL, time_left=500)) for _ in range(3)]
        await settle()
        self.assertEqual(len(fake.calls), 1)
        fake.gate.set()
        self.assertEqual(await asyncio.gather(*tasks), ["một"] * 3)
        self.assertEqual((len(fake.calls), r.calls, r.cache_hits), (1, 1, 2))

    async def test_cancelled_follower_leaves_the_call_alone(self):
        r, fake = make(reply("một"))
        fake.gate = asyncio.Event()
        owner, follower, third = [asyncio.create_task(r.read(IMAGE, label=LABEL, time_left=500))
                                  for _ in range(3)]
        await settle()
        follower.cancel()
        await settle()
        fake.gate.set()
        self.assertEqual(await asyncio.gather(owner, third), ["một", "một"])
        self.assertTrue(follower.cancelled())

    async def test_cancelled_owner_releases_followers(self):
        r, fake = make("hang")
        owner = asyncio.create_task(r.read(IMAGE, label=LABEL, time_left=500))
        await settle()
        follower = asyncio.create_task(r.read(IMAGE, label=LABEL, time_left=500))
        await settle()
        owner.cancel()
        self.assertIsNone(await asyncio.wait_for(follower, 2))
        self.assertTrue(owner.cancelled())

    async def test_failure_is_not_cached(self):
        r, fake = make(RuntimeError("boom"), reply(None), reply("được"))
        results = [await r.read(IMAGE, label=LABEL, time_left=500) for _ in range(4)]
        self.assertEqual(results, [None, None, "được", "được"])
        self.assertEqual((len(fake.calls), r.failures, r.cache_hits), (3, 2, 1))

    async def test_concurrent_failure_shared_but_not_cached(self):
        r, fake = make(RuntimeError("boom"), reply("được"))
        fake.gate = asyncio.Event()
        tasks = [asyncio.create_task(r.read(IMAGE, label=LABEL, time_left=500)) for _ in range(2)]
        await settle()
        fake.gate.set()
        self.assertEqual(await asyncio.gather(*tasks), [None, None])
        self.assertEqual((len(fake.calls), r.failures), (1, 1))
        self.assertEqual(await r.read(IMAGE, label=LABEL, time_left=500), "được")


class LastCallTest(unittest.IsolatedAsyncioTestCase):
    async def test_restored_after_success_failure_and_timeout(self):
        for outcome in (reply(), RuntimeError("boom"), "hang"):
            r, fake = make(outcome, transcribe_timeout_sec=0.01)
            await r.read(IMAGE, label=LABEL, time_left=500)
            self.assertIs(fake.last_call, MAIN_STATS)
            self.assertEqual(r.last_call, {"attempts": 1, "side_call": 1})

    async def test_restored_on_cancellation(self):
        r, fake = make(asyncio.CancelledError())
        with self.assertRaises(asyncio.CancelledError):
            await r.read(IMAGE, label=LABEL, time_left=500)
        self.assertIs(fake.last_call, MAIN_STATS)

    async def test_client_without_last_call(self):
        r, fake = make()
        del fake.last_call
        fake.chat = mock.AsyncMock(return_value=reply("được"))
        self.assertEqual(await r.read(IMAGE, label=LABEL, time_left=500), "được")
        self.assertFalse(hasattr(fake, "last_call"))


class Gateway:
    """Stands in for the OpenAI SDK client under a real LLMClient."""

    def __init__(self):
        self.calls = []
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return ChatCompletion.model_validate({
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": kwargs["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "MST: 0101234567\nĐộ chắc: cao"}}],
            "usage": {"prompt_tokens": 2100, "completion_tokens": 40, "total_tokens": 2140}})


class RealClientTest(unittest.IsolatedAsyncioTestCase):
    async def test_side_call_counts_tokens_and_keeps_main_stats(self):
        llm.reset_limiters()
        settings = Settings(model=PRO)
        settings.transcribe_model = "v-swift"
        gateway = Gateway()
        client = llm.LLMClient(base_url="http://gateway.invalid/v1", api_key="sk-test", settings=settings,
                               client=gateway)
        await client.chat([{"role": "user", "content": "xin chào"}])
        main_stats = client.last_call
        r = reader.Reader(client, settings)
        with mock.patch.dict(os.environ, {reader.MODELS_ENV: f"{PRO},{SWIFT}"}):
            text = await r.read(IMAGE, label=LABEL, time_left=500)
        self.assertEqual(text, "MST: 0101234567\nĐộ chắc: cao")
        self.assertIs(client.last_call, main_stats)
        self.assertEqual(r.last_call["attempts"], 1)
        self.assertEqual((client.n_calls, client.total_prompt_tokens, client.total_completion_tokens),
                         (2, 4200, 80))
        side = gateway.calls[1]
        self.assertEqual((side["model"], side["max_tokens"]), (SWIFT, 2000))
        self.assertAlmostEqual(side["timeout"], 30.0, places=1)     # real clock
        self.assertEqual(side["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}})   # "low"
        self.assertEqual([m["role"] for m in side["messages"]], ["system", "user"])


class FallbackGateway(Gateway):
    """The main model is shut out; every other model answers."""

    async def create(self, **kwargs):
        if kwargs["model"] == PRO:
            self.calls.append(kwargs)
            raise openai.RateLimitError("Rate limit exceeded", body=None, response=httpx2.Response(
                429, request=httpx2.Request("POST", "http://gateway.invalid/v1/chat/completions")))
        return await super().create(**kwargs)


class FallbackTest(unittest.IsolatedAsyncioTestCase):
    """The reader shares the client with the main calls (`Settings.fallback_model`)."""

    def setUp(self):
        llm.reset_limiters()
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(reader.MODELS_ENV, None)
        self.now = 0.0
        self.gateway = FallbackGateway()

    async def sleep(self, seconds):
        self.now += seconds
        await asyncio.sleep(0)

    def client(self, **settings):
        self.settings = Settings(model=PRO, fallback_model="v-swift", **settings)
        return llm.LLMClient(base_url="http://gateway.invalid/v1", api_key="sk-test", settings=self.settings,
                             client=self.gateway, sleep=self.sleep, clock=lambda: self.now)

    async def test_side_call_429s_do_not_switch_the_main_model(self):
        client = self.client(transcribe_timeout_sec=400.0)      # longer than fallback_after_sec
        r = reader.Reader(client, self.settings)
        self.assertEqual(r.model, PRO)
        self.assertIsNone(await r.read(IMAGE, label=LABEL, time_left=500))
        self.assertGreater(self.now, 300)
        self.assertEqual((client.fallback_used, r.failures), (False, 1))
        self.assertEqual({call["model"] for call in self.gateway.calls}, {PRO})

    async def test_reader_on_the_main_model_follows_the_switch(self):
        client = self.client()
        r = reader.Reader(client, self.settings)
        await client.chat([{"role": "user", "content": "xin chào"}], time_left=540)
        self.assertEqual((client.fallback_used, client.model), (True, SWIFT))
        main_stats = client.last_call
        sent = len(self.gateway.calls)
        before = self.now
        self.assertEqual(await r.read(IMAGE, label=LABEL, time_left=400), "MST: 0101234567\nĐộ chắc: cao")
        side = self.gateway.calls[sent:]
        self.assertEqual([call["model"] for call in side], [SWIFT])     # one request, straight to the fallback
        self.assertEqual(self.now, before)                              # behind no pause of the main model's limiter
        self.assertEqual((side[0]["max_tokens"], side[0]["extra_body"]),
                         (2000, {"chat_template_kwargs": {"enable_thinking": False}}))
        self.assertNotIn("reasoning_effort", side[0])
        self.assertIs(client.last_call, main_stats)
        self.assertEqual(r.stats(), {"calls": 1, "cache_hits": 0, "failures": 0, "skipped_late": 0})

    async def test_reader_with_a_model_of_its_own_is_untouched(self):
        client = self.client(transcribe_model="v-flash")
        r = reader.Reader(client, self.settings)
        flash = "vnptai-hackathon-2026/v-flash"
        self.assertEqual(await r.read(IMAGE, label=LABEL, time_left=500), "MST: 0101234567\nĐộ chắc: cao")
        await client.chat([{"role": "user", "content": "xin chào"}], time_left=540)
        self.assertTrue(client.fallback_used)
        self.assertEqual(await r.read(OTHER, label=LABEL, time_left=400), "MST: 0101234567\nĐộ chắc: cao")
        self.assertEqual((self.gateway.calls[0]["model"], self.gateway.calls[-1]["model"]), (flash, flash))


class ModelTest(unittest.TestCase):
    def test_resolution(self):
        env = f"{PRO}, {SWIFT} ,vnptai-hackathon-2026/v-flash"
        for wanted, main, models, expected in (
            ("", PRO, env, PRO),                            # nothing asked for: the main model
            (None, PRO, None, PRO),
            ("v-swift", PRO, env, SWIFT),                   # the end of a listed name
            (" v-swift ", PRO, env, SWIFT),
            (SWIFT, PRO, env, SWIFT),                       # a full name
            ("other/v-swift", PRO, env, "other/v-swift"),   # a full name the variable does not list
            ("v-swift", PRO, None, SWIFT),                  # no variable: the main model's prefix
            ("v-swift", PRO, "", SWIFT),
            ("v-swift", "v-pro", None, "v-swift"),          # nothing to borrow a prefix from
            ("v-swift", "", None, "v-swift"),
        ):
            self.assertEqual(reader.resolve_model(wanted, main, models), expected, (wanted, main, models))

    def test_reader_reads_the_environment(self):
        r, _ = make(transcribe_model="v-swift", model="a/v-pro")
        with mock.patch.dict(os.environ, {reader.MODELS_ENV: "b/v-pro,b/v-swift"}):
            self.assertEqual(r.model, "b/v-swift")
        with mock.patch.dict(os.environ):
            os.environ.pop(reader.MODELS_ENV, None)
            self.assertEqual(r.model, "a/v-swift")
        r, _ = make(model="a/v-pro")
        self.assertEqual(r.model, "a/v-pro")


if __name__ == "__main__":
    unittest.main()

import copy
import json
import unittest

from vharness.contracts import IMAGE_NOTES_FILE, Settings, ToolCall, ToolResult
from vharness.history import IMAGE_DROPPED, IMAGE_DROPPED_NOTED, SCREENSHOT_DROPPED, SHORT_TOOL_RESULT, History

IMG = "data:image/png;base64,AAAA"


def check_invariant(messages):
    """Every tool_call is answered by exactly one tool message before the next non-tool message."""
    pending = []
    for m in messages:
        if m["role"] == "tool":
            assert m["tool_call_id"] in pending, f"orphan tool message {m['tool_call_id']}"
            pending.remove(m["tool_call_id"])
            continue
        assert not pending, f"unanswered calls {pending}"
        pending = [c["id"] for c in m.get("tool_calls") or []]
        for c in m.get("tool_calls") or []:
            assert isinstance(json.loads(c["function"]["arguments"]), dict)
    assert not pending, f"unanswered calls {pending}"


def count_images(messages):
    return sum(p["type"] == "image_url" for m in messages if isinstance(m["content"], list) for p in m["content"])


def assistant(*ids, content=None, reasoning=None, args="{}"):
    m = {"role": "assistant", "content": content, "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "run_shell", "arguments": args}} for i in ids]}
    if reasoning:
        m["reasoning_content"] = reasoning
    return m


class HistoryTest(unittest.TestCase):
    def make(self, turns=0, *, size=5000, images=3, **kw):
        h = History("SYS" * 1000, "INS" * 1000, Settings(max_images_in_context=images, context_budget_tokens=40000, keep_reasoning_in_history=True))
        for i in range(turns):
            self.turn(h, f"c{i}", ToolResult("x" * size), **kw)
        return h

    def turn(self, h, cid, result, **kw):
        h.add_assistant(assistant(cid, **kw))
        h.add_tool_result(ToolCall(cid, "run_shell", {}), result)
        check_invariant(h.messages())

    def assert_shape(self, h, before):
        after = h.messages()
        check_invariant(after)
        self.assertEqual([(m["role"], m.get("tool_call_id")) for m in before],
                         [(m["role"], m.get("tool_call_id")) for m in after])
        self.assertEqual(before[:2], after[:2])

    def test_initial_messages_and_isolation(self):
        h = self.make(1)
        got = h.messages()
        self.assertEqual([m["role"] for m in got], ["system", "user", "assistant", "tool"])
        got[2]["tool_calls"][0]["id"] = "hacked"
        got.clear()
        self.assertEqual(h.messages()[2]["tool_calls"][0]["id"], "c0")

    def test_add_assistant_copies_input(self):
        h, m = self.make(), {"role": "assistant", "content": "a"}
        h.add_assistant(m)
        m["content"] = "b"
        self.assertEqual(h.messages()[-1]["content"], "a")

    def test_image_result_layout(self):
        h = self.make()
        self.turn(h, "a", ToolResult("t", images=[IMG, IMG]))
        self.assertEqual([p["type"] for p in h.messages()[-1]["content"]], ["image_url", "image_url", "text"])

    def test_old_images_dropped(self):
        h = self.make()
        for i in range(5):
            self.turn(h, f"i{i}", ToolResult(f"t{i}", images=[IMG]))
        ms = h.messages()
        self.assertEqual(count_images(ms), 3)
        self.assertEqual(count_images(ms[-6:]), 3)
        self.assertIn("view_image", ms[3]["content"][0]["text"])
        self.assertEqual(ms[3]["content"][1]["text"], "t0")

    def test_one_result_with_too_many_images_keeps_newest(self):
        h = self.make()
        self.turn(h, "a", ToolResult("t", images=[IMG + str(i) for i in range(5)]))
        left = [p["image_url"]["url"][-1] for p in h.messages()[-1]["content"] if p["type"] == "image_url"]
        self.assertEqual(left, ["2", "3", "4"])

    def test_parallel_calls(self):
        h = self.make()
        h.add_assistant(assistant("a", "b"))
        for i in "ab":
            h.add_tool_result(ToolCall(i, "run_shell", {}), ToolResult(i))
        check_invariant(h.messages())

    def test_unanswered_calls_closed_before_next_message(self):
        h = self.make()
        h.add_assistant(assistant("a", "b"))
        h.add_tool_result(ToolCall("a", "run_shell", {}), ToolResult("a"))
        h.add_user("hi")
        check_invariant(h.messages())
        self.assertEqual(h.messages()[-1], {"role": "user", "content": "hi"})

    def test_orphan_and_duplicate_results_rejected(self):
        h = self.make(1)
        for cid in ("c0", "zz"):
            with self.assertRaises(ValueError):
                h.add_tool_result(ToolCall(cid, "run_shell", {}), ToolResult("again"))
        check_invariant(h.messages())

    def test_approx_chars(self):
        h = History("ab", "cd", Settings(context_budget_tokens=40000, keep_reasoning_in_history=True))
        self.assertEqual(h.approx_chars(), 4)
        h.add_assistant({"role": "assistant", "content": "xyz", "reasoning_content": "12345"})
        self.assertEqual(h.approx_chars(), 12)
        base = h.approx_chars()
        h.add_assistant(assistant("a"))
        base = h.approx_chars()
        h.add_tool_result(ToolCall("a", "x", {}), ToolResult("t", images=[IMG]))
        self.assertEqual(h.approx_chars() - base, 4001)

    def test_compact_noop_within_budget(self):
        h = self.make(10)
        before = h.messages()
        self.assertFalse(h.compact(40000))
        self.assertEqual(before, h.messages())

    def test_compact_removes_reasoning_first(self):
        h = self.make(10, size=1000, reasoning="r" * 10000)
        before = h.messages()
        self.assertTrue(h.compact(40001))
        after = h.messages()
        self.assert_shape(h, before)
        self.assertNotIn("reasoning_content", after[2])
        self.assertEqual([m["content"] for m in before], [m["content"] for m in after])
        self.assertEqual(before[-6:], after[-6:])

    def test_compact_tool_results_oldest_first_and_stops_at_target(self):
        h = self.make(12)
        before, size = h.messages(), h.approx_chars()
        self.assertTrue(h.compact(50000))
        after = h.messages()
        self.assert_shape(h, before)
        target = size * 0.6 * 40000 / 50000
        self.assertLessEqual(h.approx_chars(), target)
        self.assertGreater(h.approx_chars() + 5000, target)
        elided = [m["content"] != b["content"] for m, b in zip(after, before) if m["role"] == "tool"]
        self.assertEqual(elided, sorted(elided, reverse=True))
        self.assertFalse(elided[-3])
        self.assertIn("5000", after[3]["content"])

    def test_compact_shortens_assistant_content_and_long_arguments(self):
        args = json.dumps({"path": "/app/a.py", "content": "y" * 9000})
        h = self.make(8, size=10, content="z" * 3000, args=args)
        before = h.messages()
        self.assertTrue(h.compact(400000))
        after = h.messages()
        self.assert_shape(h, before)
        self.assertLessEqual(len(after[2]["content"]), 500)
        short = json.loads(after[2]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(short["path"], "/app/a.py")
        self.assertLess(len(short["content"]), 201)
        self.assertTrue(short["content"].startswith("<<<") and short["content"].endswith(">>>"))
        self.assertIn("KHÔNG phải nội dung thật", short["content"])
        self.assertEqual(before[-2:], after[-2:])

    def test_compact_uses_the_ratio_of_the_request_actually_sent(self):
        h = self.make(12)
        sent = h.approx_chars()
        h.messages()                                      # the request; its prompt is measured at sent / 2 tokens
        h.add_assistant(assistant("new"))
        h.add_tool_result(ToolCall("new", "run_shell", {}), ToolResult("n" * 15000))
        h._settings.context_budget_tokens = budget = 30000
        self.assertTrue(h.compact(sent // 2))
        self.assertLessEqual(h.approx_chars() / 2, 0.6 * budget + 1)
        self.assertEqual(h.messages()[-1]["content"], "n" * 15000)

    def test_protected_tail_is_shortened_when_it_alone_exceeds_the_budget(self):
        h = self.make(6, size=20000)
        before = h.messages()
        h._settings.context_budget_tokens = 25000        # 2 chars per token below: 50,000 chars, the tail has 60,000
        self.assertTrue(h.compact(h.approx_chars() // 2))
        after = h.messages()
        self.assert_shape(h, before)
        self.assertLessEqual(h.approx_chars() / 2, 25000)
        self.assertEqual(before[-2:], after[-2:])
        self.assertTrue(after[-5]["content"].startswith("xxx"))      # clipped, not dropped
        self.assertLess(len(after[-5]["content"]), 2000)
        self.assertEqual(before[-3], after[-3])                      # stops as soon as it fits

    def test_tail_untouched_when_it_fits_the_budget(self):
        h = self.make(12)
        before = h.messages()
        h._settings.context_budget_tokens = 13000        # tail + head = 21,000 chars: over the 60% target, under budget
        h.compact(h.approx_chars() // 2)
        self.assertEqual(before[-6:], h.messages()[-6:])

    def test_repeated_turns_stay_within_budget(self):
        h = self.make()
        h._settings.context_budget_tokens = 20000
        for i in range(30):
            sent = h.approx_chars()
            h.messages()
            h.add_assistant(assistant(f"t{i}"))
            h.add_tool_result(ToolCall(f"t{i}", "run_shell", {}), ToolResult("x" * 15000))
            h.compact(sent // 2)
            check_invariant(h.messages())
            self.assertLessEqual(h.approx_chars() // 2, 20000)

    def test_compact_judges_the_next_prompt_not_the_last(self):
        h = self.make(2)
        h._settings.context_budget_tokens = 20000
        sent = h.approx_chars()
        h.messages()
        ids = [f"p{i}" for i in range(10)]
        h.add_assistant(assistant(*ids))
        for i in ids:
            h.add_tool_result(ToolCall(i, "run_shell", {}), ToolResult(i + "y" * 8000))
        self.assertLess(sent // 2, 20000)
        self.assertTrue(h.compact(sent // 2))             # 8K tokens sent, but 48K would be next
        after = h.messages()
        check_invariant(after)
        self.assertLessEqual(h.approx_chars() / 2, 20000)
        self.assertTrue(all(m["content"].startswith(i) for i, m in zip(ids, after[-10:])))

    def test_compact_without_usage_figures(self):
        h = self.make(10)
        self.assertFalse(h.compact(0))

    def test_emergency_keeps_what_the_model_has_not_seen(self):
        h = self.make(3)
        ids = [f"p{i}" for i in range(8)]
        h.add_assistant(assistant(*ids, args=json.dumps({"command": "z" * 900})))
        for i in ids:
            h.add_tool_result(ToolCall(i, "run_shell", {}), ToolResult(i + "y" * 8000, images=[IMG] if i in ("p1", "p7") else []))
        h.messages()                                      # the request that gets rejected
        before = h.messages()
        for _ in range(2):
            h.emergency_compact()
            after = h.messages()
            self.assert_shape(h, before)
            for i, m in zip(ids, after[-8:]):
                text = m["content"] if isinstance(m["content"], str) else m["content"][-1]["text"]
                self.assertTrue(text.startswith(i))
                self.assertNotIn("cũ", str(m["content"]))
            self.assertLess(len(after[-8]["content"]), 2000)
            self.assertEqual(before[-4:], after[-4:])
            self.assertEqual(count_images(after), 2)
            self.assertIn("Đã lược kết quả cũ", after[3]["content"])
        h.add_assistant({"role": "assistant", "content": "đã đọc"})     # now they are seen
        h.add_user("tiếp")
        h.emergency_compact()
        self.assertIn("Đã lược kết quả cũ", h.messages()[-10]["content"])
        self.assertEqual(count_images(h.messages()), 1)

    def test_results_the_model_has_not_seen_are_clipped_not_dropped(self):
        h = self.make(3)
        sent = h.approx_chars()
        h.messages()
        ids = [f"p{i}" for i in range(9)]
        h.add_assistant(assistant(*ids))
        for i in ids:
            h.add_tool_result(ToolCall(i, "run_shell", {}), ToolResult(i + "y" * 8000, images=[IMG] if i == "p7" else []))
        h._settings.context_budget_tokens = 8000
        self.assertTrue(h.compact(sent // 2))
        after = h.messages()
        check_invariant(after)
        for i, m in zip(ids[:-2], after[-9:-2]):
            self.assertTrue(m["content"].startswith(i))
            self.assertIn("đã lược", m["content"])
        self.assertIn("Đã lược kết quả cũ", after[3]["content"])
        self.assertEqual(count_images(after), 1)

    def test_compact_long_invalid_arguments_become_valid(self):
        h = self.make()
        h.add_assistant(assistant("a", args="{bad" * 1000))
        h.add_tool_result(ToolCall("a", "x", None), ToolResult("err"))
        for i in range(4):
            self_args = assistant(f"n{i}")
            h.add_assistant(self_args)
            h.add_tool_result(ToolCall(f"n{i}", "x", {}), ToolResult("ok"))
        h.compact(400000)
        check_invariant(h.messages())

    def test_long_non_string_argument_shortened(self):
        args = json.dumps({"path": "/a.json", "content": {"k": "y" * 9000}})
        h = self.make(5, size=10, args=args)
        h.compact(4_000_000)
        short = json.loads(h.messages()[2]["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(short["path"], "/a.json")
        self.assertIn("KHÔNG phải nội dung thật", short["content"])

    def test_elided_result_wording(self):
        h = self.make(1)
        self.turn(h, "i", ToolResult("t" * 9_999_999, images=[IMG]))
        for i in range(3):
            self.turn(h, f"n{i}", ToolResult("ok"))
        h.emergency_compact()
        for i, n in ((3, "5000"), (5, "9999999")):
            text = h.messages()[i]["content"]
            self.assertIn(n, text)
            self.assertIn("KHÔNG chạy lại lệnh làm thay đổi trạng thái", text)
            self.assertLessEqual(len(text), 200)

    def screen_turn(self, h, *ids, name="screen"):
        h.add_assistant(assistant(*ids))
        for i in ids:
            h.add_tool_result(ToolCall(i, name, {}), ToolResult(f"t-{i}", images=[IMG]))

    def pictures(self, h):
        return [m["tool_call_id"] for m in h.messages() if m["role"] == "tool" and count_images([m])]

    def test_only_newest_screenshots_kept(self):
        h = self.make(images=2)
        self.screen_turn(h, "v1", name="view_image")
        for i in range(5):
            self.screen_turn(h, f"s{i}")
        self.assertEqual(self.pictures(h), ["v1", "s2", "s3", "s4"])       # the two limits are independent
        old = h.messages()[5]["content"]
        self.assertIn("gọi screen", old[0]["text"])
        self.assertEqual(old[1]["text"], "t-s0")
        for i in (2, 3):
            self.screen_turn(h, f"v{i}", name="view_image")
        self.assertEqual(self.pictures(h), ["s2", "s3", "s4", "v2", "v3"])
        check_invariant(h.messages())

    def test_unseen_screenshots_of_one_reply_all_kept(self):
        h = self.make()
        self.screen_turn(h, "a")
        self.screen_turn(h, *"bcdef")
        self.assertEqual(self.pictures(h), list("bcdef"))
        self.screen_turn(h, "g")
        self.assertEqual(self.pictures(h), list("efg"))

    def test_drop_newest_image(self):
        h = self.make()
        self.assertFalse(h.drop_newest_image())
        for i in range(2):
            self.turn(h, f"i{i}", ToolResult(f"t{i}", images=[IMG, IMG + "2"]))
        for left in (2, 1, 0):
            self.assertTrue(h.drop_newest_image())
            check_invariant(h.messages())
            self.assertEqual(count_images(h.messages()), left)
        self.assertFalse(h.drop_newest_image())
        last = h.messages()[-1]["content"]
        self.assertIn("không gửi được", last[0]["text"])
        self.assertEqual(last[-1]["text"], "t1")

    def test_drop_newest_starts_at_the_end(self):
        h = self.make()
        for i in range(2):
            self.turn(h, f"i{i}", ToolResult("t", images=[IMG]))
        h.drop_newest_image()
        self.assertEqual([m["content"][0]["type"] for m in h.messages() if m["role"] == "tool"], ["image_url", "text"])

    def test_consecutive_user_messages_merge(self):
        h = self.make()
        h.add_user("một")
        self.assertEqual(h.messages()[1], {"role": "user", "content": "INS" * 1000 + "\n\nmột"})
        h.add_assistant({"role": "assistant", "content": "a"})
        h.add_user("hai")
        h.add_user("ba")
        self.assertEqual([m["role"] for m in h.messages()], ["system", "user", "assistant", "user"])
        self.assertEqual(h.messages()[-1]["content"], "hai\n\nba")

    def test_strip_reasoning(self):
        h = self.make(5, reasoning="r" * 10)
        before = h.messages()
        self.assertIn("reasoning_content", before[-2])
        h.strip_reasoning()
        for m in before:
            m.pop("reasoning_content", None)
        self.assertEqual(h.messages(), before)

    def test_compact_idempotent(self):
        h = self.make(12, content="z" * 3000, reasoning="r" * 100)
        self.assertTrue(h.compact(4_000_000))
        first = h.messages()
        self.assertFalse(h.compact(4_000_000))
        h.emergency_compact()
        second = h.messages()
        h.emergency_compact()
        self.assertEqual(second, h.messages())
        self.assertEqual(first[:-6], second[:-6])

    def test_emergency(self):
        h = self.make(3, content="z" * 3000, reasoning="r" * 900)
        h.add_user("u" * 3000)
        for i in range(4):
            self.turn(h, f"i{i}", ToolResult("t" * 1000, images=[IMG]))
        before = h.messages()
        h.emergency_compact()
        after = h.messages()
        self.assert_shape(h, before)
        self.assertEqual(count_images(after), 1)
        self.assertEqual(before[-1], after[-1])
        self.assertTrue(all(len(str(m)) < 1000 for m in after[2:-4]))

    def test_emergency_on_short_history(self):
        h = self.make()
        before = h.messages()
        h.emergency_compact()
        self.assertEqual(before, h.messages())



def reasoned(call_id, chars=3000, name="run_shell", content=None):
    """A reply the way this model family gives it: no text, everything in the reasoning; figures in the middle."""
    reasoning = "đầu " + "m" * (chars - 20) + f" số liệu {call_id} cuối"
    return {"role": "assistant", "content": content, "reasoning_content": reasoning, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}]}


class ReadingDigestTest(unittest.TestCase):
    """`Settings.reading_digest_chars`: more of the reasoning is kept for the reply right after data arrived."""

    def history(self, **settings):
        settings.setdefault("reasoning_digest_chars", 600)
        return History("s", "i", Settings(**settings))

    def after(self, name, result, *, then=1, **settings):
        """Length of the digest of the reply that follows `result` of tool `name` (and of `then` - 1 more)."""
        h = self.history(**settings)
        h.add_assistant(reasoned("c0", name=name))
        h.add_tool_result(ToolCall("c0", name, {}), result)
        lengths = []
        for n in range(1, then + 1):
            h.add_assistant(reasoned(f"c{n}"))
            lengths.append(len(h.messages()[-1]["content"]))
            h.add_tool_result(ToolCall(f"c{n}", "run_shell", {}), ToolResult("ok"))
        return lengths if then > 1 else lengths[0]

    def test_more_is_kept_right_after_data_to_read(self):
        normal, reading = 600 + len(" […] "), 1500 + len(" […] ")
        self.assertEqual(self.after("view_image", ToolResult("a.png", images=[IMG])), reading)
        self.assertEqual(self.after("run_shell", ToolResult("x" * 1501)), reading)
        # not data: a short output, a picture that did not come, a file written, a screenshot
        self.assertEqual(self.after("run_shell", ToolResult("x" * 1500)), normal)
        self.assertEqual(self.after("view_image", ToolResult("Lỗi view_image: Không tìm thấy file /a.png.")), normal)
        self.assertEqual(self.after("view_image", ToolResult("ĐÃ XEM đúng ảnh này; " + "x" * 3000)), normal)
        self.assertEqual(self.after("write_file", ToolResult("x" * 5000)), normal)
        self.assertEqual(self.after("screen", ToolResult("màn hình " + "x" * 3000, images=[IMG])), normal)

    def test_only_the_reply_that_follows(self):
        self.assertEqual(self.after("view_image", ToolResult("a.png", images=[IMG]), then=3), [1505, 605, 605])
        h = self.history()
        h.add_assistant(reasoned("c0"))
        self.assertEqual(len(h.messages()[-1]["content"]), 605)     # nothing was read before the first reply

    def test_head_and_tail_of_the_reading(self):
        h = self.history()
        h.add_assistant(reasoned("c0"))
        h.add_tool_result(ToolCall("c0", "run_shell", {}), ToolResult("x" * 5000))
        h.add_assistant(reasoned("c1"))
        content = h.messages()[-1]["content"]
        self.assertTrue(content.startswith("đầu ") and content.endswith("số liệu c1 cuối"))
        head, tail = content.split(" […] ")
        self.assertEqual((len(head), len(tail)), (600, 900))
        self.assertNotIn("reasoning_content", h.messages()[-1])

    def test_one_data_result_among_several_is_enough(self):
        h = self.history()
        m = reasoned("a")
        m["tool_calls"].append({"id": "b", "type": "function", "function": {"name": "view_image", "arguments": "{}"}})
        m["tool_calls"].append({"id": "c", "type": "function", "function": {"name": "run_shell", "arguments": "{}"}})
        h.add_assistant(m)
        h.add_tool_result(ToolCall("a", "run_shell", {}), ToolResult("ok"))
        h.add_tool_result(ToolCall("b", "view_image", {}), ToolResult("a.png", images=[IMG]))
        h.add_tool_result(ToolCall("c", "run_shell", {}), ToolResult("ok"))
        h.add_user("nhắc việc")
        h.add_assistant(reasoned("d"))
        self.assertEqual(len(h.messages()[-1]["content"]), 1505)
        check_invariant(h.messages() + [{"role": "tool", "tool_call_id": "d", "content": ""}])

    def test_desktop_digest_is_unchanged_by_screenshots(self):
        h = self.history(reasoning_digest_chars=500)
        for n in range(4):
            h.add_assistant(reasoned(f"c{n}", name="screen"))
            self.assertEqual(len(h.messages()[-1]["content"]), 505)
            h.add_tool_result(ToolCall(f"c{n}", "screen", {}), ToolResult("x" * 2000, images=[IMG]))

    def test_real_text_is_never_replaced(self):
        h = self.history()
        h.add_assistant(reasoned("c0"))
        h.add_tool_result(ToolCall("c0", "run_shell", {}), ToolResult("x" * 5000))
        h.add_assistant(reasoned("c1", content="lời"))
        self.assertEqual(h.messages()[-1]["content"], "lời")

    def test_off_switches(self):
        data = ToolResult("x" * 5000)
        self.assertEqual(self.after("run_shell", data, reading_digest_chars=0), 605)
        self.assertEqual(self.after("run_shell", data, reading_digest_chars=-1), 605)
        self.assertEqual(self.after("run_shell", data, reading_digest_chars=400), 605)      # never less than normal
        self.assertEqual(self.after("run_shell", data, reading_digest_chars=900), 905)
        for digest in (0, -1):      # no digest at all: none after data either
            h = self.history(reasoning_digest_chars=digest)
            h.add_assistant(reasoned("c0"))
            h.add_tool_result(ToolCall("c0", "run_shell", {}), data)
            h.add_assistant(reasoned("c1"))
            self.assertIsNone(h.messages()[-1]["content"])
        h = self.history(keep_reasoning_in_history=True)
        h.add_assistant(reasoned("c0"))
        h.add_tool_result(ToolCall("c0", "run_shell", {}), data)
        h.add_assistant(reasoned("c1"))
        self.assertIsNone(h.messages()[-1]["content"])
        self.assertEqual(len(h.messages()[-1]["reasoning_content"]), 3000)


class ReadingCompactionTest(unittest.TestCase):
    """compact() takes the reading digests last, first to about 800 chars, and to 300 only for the budget."""

    TURNS = 12
    READINGS = (2, 4, 6, 8, 10)     # the replies that follow a long result; the other replies get the normal digest

    def build(self, budget):
        """Twelve turns; odd ones read 5,000 chars. Returns the history and its size, which is also the token
        count handed to compact(): one char is one token, so `budget` is in chars."""
        h = History("s", "i", Settings(reasoning_digest_chars=600, context_budget_tokens=budget))
        for n in range(self.TURNS):
            h.add_assistant(reasoned(f"c{n}"))
            h.add_tool_result(ToolCall(f"c{n}", "run_shell", {}), ToolResult("x" * 5000 if n % 2 else "ok"))
        sent = h.messages()
        self.assertEqual([len(sent[2 + 2 * n]["content"]) for n in self.READINGS], [1505] * 5)
        return h, h.approx_chars()

    @staticmethod
    def state(h):
        messages = h._messages
        replies = [len(messages[2 + 2 * n]["content"]) for n in range(ReadingCompactionTest.TURNS)]
        results = [len(messages[3 + 2 * n]["content"]) for n in range(ReadingCompactionTest.TURNS)]
        return replies, results

    def test_order_sizes_fixed_point_and_budget(self):
        _, full = self.build(10 ** 6)
        stages = set()
        for budget in range(full + 500, 1500, -250):
            with self.subTest(budget=budget):
                h, tokens = self.build(budget)
                changed = h.compact(tokens)
                self.assertEqual(changed, full > budget)
                size = h.approx_chars()
                replies, results = self.state(h)
                readings = [replies[n] for n in self.READINGS]
                plain_old = [replies[n] for n in (0, 1, 3, 5, 7)]       # turns 0-8 are older than the kept tail
                old_results = [results[n] for n in (1, 3, 5, 7)]

                # idempotence: every replacement is below the threshold that triggers it
                snapshot = copy.deepcopy(h._messages)     # not messages(): that would start a new request
                for _ in range(3):
                    self.assertFalse(h.compact(tokens))
                self.assertEqual(h._messages, snapshot)
                check_invariant(snapshot)

                # sizes: untouched, about 800 (head and tail kept), or cut like any other reply
                for n, length in zip(self.READINGS, readings):
                    self.assertTrue(length == 1505 or 800 <= length < 1000 or length < 500, (n, length))
                    content = h._messages[2 + 2 * n]["content"]
                    self.assertTrue(content.startswith("đầu "), content[:30])
                    if length >= 800:
                        self.assertTrue(content.endswith(f"số liệu c{n} cuối"), content[-30:])
                self.assertEqual(replies[11], 605)      # the newest turn is never touched
                self.assertEqual(results[11], 5000)

                # order: a reading older than the tail shrinks only after everything else there did
                if any(length < 1505 for length in readings[:4]):
                    self.assertTrue(all(length < 500 for length in plain_old), plain_old)
                    self.assertTrue(all(length < 300 for length in old_results), old_results)
                # ...and none goes below ~800 before all of them are there and the tail has given what it has
                if any(length < 800 for length in readings):
                    self.assertTrue(all(length < 1000 for length in readings), readings)
                    self.assertLess(replies[9], 500)
                    self.assertLess(results[9], 300)
                    stages.add("hard")
                elif any(length < 1505 for length in readings):
                    stages.add("gentle")
                elif changed:
                    stages.add("untouched")

                # budget: over it only when nothing is left to shrink
                if size > budget:
                    self.assertTrue(all(length < 500 for length in readings), (size, readings))
                    self.assertTrue(all(length < 500 for length in replies[:11]), replies)
        self.assertEqual(stages, {"untouched", "gentle", "hard"})

    def test_readings_alone_cannot_hold_the_history_over_the_budget(self):
        h, tokens = self.build(10 ** 6)
        # everything else at its smallest, the readings at ~800: just below that the readings have to give way
        probe, _ = self.build(1)
        probe.compact(tokens)
        floor = probe.approx_chars()
        gentle_room = sum(828 - 325 for _ in self.READINGS)
        budget = floor + gentle_room - 300
        h, tokens = self.build(budget)
        self.assertTrue(h.compact(tokens))
        self.assertLessEqual(h.approx_chars(), budget)
        readings = [self.state(h)[0][n] for n in self.READINGS]
        self.assertTrue(any(length < 500 for length in readings), readings)
        self.assertTrue(any(length >= 800 for length in readings), readings)      # and no more of them than needed

    def test_without_the_feature_they_are_ordinary_replies(self):
        h = History("s", "i", Settings(reasoning_digest_chars=600, reading_digest_chars=0, context_budget_tokens=20000))
        for n in range(self.TURNS):
            h.add_assistant(reasoned(f"c{n}"))
            h.add_tool_result(ToolCall(f"c{n}", "run_shell", {}), ToolResult("x" * 5000 if n % 2 else "ok"))
        h.messages()
        self.assertTrue(h.compact(h.approx_chars()))
        replies, _ = self.state(h)
        self.assertTrue(all(length < 500 for length in replies[:9]), replies)       # all cut to 300, none held at 800

    def test_emergency_compaction_spares_nothing(self):
        h, _ = self.build(10 ** 6)
        h.emergency_compact()
        replies, _ = self.state(h)
        self.assertTrue(all(length < 500 for length in replies[:10]), replies)
        self.assertEqual(replies[10], 1505)     # among the last four messages


if __name__ == "__main__":
    unittest.main()


class ReasoningDefaultTest(unittest.TestCase):
    def test_reasoning_is_not_kept_by_default(self):
        h = History("s", "i", Settings())
        h.add_assistant({"role": "assistant", "content": "x", "reasoning_content": "long thought"})
        self.assertNotIn("reasoning_content", h.messages()[-1])


class ReasoningDigestTest(unittest.TestCase):
    def test_reasoning_becomes_the_text_of_an_empty_reply(self):
        history = History("s", "i", Settings(reasoning_digest_chars=50))
        history.add_assistant({"role": "assistant", "content": None, "reasoning_content": "a" * 30 + "b" * 100 + "c" * 30})
        content = history.messages()[-1]["content"]
        self.assertTrue(content.startswith("a" * 20) and content.endswith("c" * 30) and "[…]" in content)
        self.assertNotIn("reasoning_content", history.messages()[-1])

    def test_off_by_default_and_never_replaces_real_text(self):
        history = History("s", "i", Settings())
        history.add_assistant({"role": "assistant", "content": None, "reasoning_content": "nghĩ"})
        self.assertIsNone(history.messages()[-1]["content"])
        history = History("s", "i", Settings(reasoning_digest_chars=50))
        history.add_assistant({"role": "assistant", "content": "lời", "reasoning_content": "nghĩ"})
        self.assertEqual(history.messages()[-1]["content"], "lời")

    def test_a_negative_value_switches_it_off(self):
        history = History("s", "i", Settings(reasoning_digest_chars=-1))
        history.add_assistant({"role": "assistant", "content": None, "reasoning_content": "nghĩ " * 50})
        self.assertIsNone(history.messages()[-1]["content"])


class ImagePlaceholderTest(unittest.TestCase):
    def history(self, written=True, tool="view_image", **settings):
        self.written = written
        history = History("SYS" * 1000, "INS" * 1000, Settings(max_images_in_context=1, **settings),
                          image_notes_exist=lambda: self.written)
        for i in range(8):
            history.add_assistant(assistant(f"v{i}"))
            history.add_tool_result(ToolCall(f"v{i}", tool, {}), ToolResult(f"/app/{i}.png", images=[IMG]))
        return history

    def test_a_dropped_image_points_to_the_notes_file_only_once_it_exists(self):
        dropped = self.history().messages()[3]["content"][0]["text"]
        self.assertEqual(dropped, IMAGE_DROPPED_NOTED)
        self.assertIn(IMAGE_NOTES_FILE, dropped)
        self.assertIn("view_image", dropped)
        self.assertEqual(self.history(written=False).messages()[3]["content"][0]["text"], IMAGE_DROPPED)
        plain = History("s", "i", Settings(max_images_in_context=1))       # nobody to ask
        for i in range(2):
            plain.add_assistant(assistant(f"v{i}"))
            plain.add_tool_result(ToolCall(f"v{i}", "view_image", {}), ToolResult("t", images=[IMG]))
        self.assertEqual(plain.messages()[3]["content"][0]["text"], IMAGE_DROPPED)

        def broken():
            raise RuntimeError("toolbox gone")

        plain = History("s", "i", Settings(max_images_in_context=0), image_notes_exist=broken)
        plain.add_assistant(assistant("v"))
        plain.add_tool_result(ToolCall("v", "view_image", {}), ToolResult("t", images=[IMG]))
        self.assertEqual(plain.messages()[3]["content"][0]["text"], IMAGE_DROPPED)

    def test_screenshots_never_get_the_notes_file_placeholder(self):
        for tools, expected in ((("screen", "view_image"), SCREENSHOT_DROPPED),
                                (("view_image", "screen"), IMAGE_DROPPED_NOTED)):
            with self.subTest(tools=tools):
                history = History("s", "i", Settings(), image_notes_exist=lambda: True)
                for name in tools:      # the last four messages: the first picture seen, the second not yet
                    history.add_assistant(assistant(name))
                    history.add_tool_result(ToolCall(name, name, {}), ToolResult(f"t-{name}", images=[IMG]))
                history.emergency_compact()
                messages = history.messages()
                self.assertEqual(count_images(messages), 1)
                self.assertEqual(messages[3]["content"][0]["text"], expected)
        history = self.history(tool="screen", max_screenshots_in_context=2)     # the ordinary limit
        self.assertEqual(history.messages()[3]["content"][0]["text"], SCREENSHOT_DROPPED)

    def test_the_placeholder_is_short_enough_to_survive_compaction_unchanged(self):
        # history.py: every replacement is shorter than the threshold that triggers it
        self.assertLess(len(IMAGE_DROPPED_NOTED) + len("/app/0.png"), SHORT_TOOL_RESULT)
        history = self.history()
        before = history.messages()
        history.emergency_compact()
        first = history.messages()
        self.assertEqual(first[3], before[3])              # placeholder + short text: nothing to gain
        self.assertEqual(count_images(first), 1)
        history.emergency_compact()
        self.assertEqual(history.messages(), first)

    def test_compaction_is_idempotent_with_dropped_images_and_long_results(self):
        history = History("SYS" * 1000, "INS" * 1000, Settings(max_images_in_context=1, context_budget_tokens=40000),
                          image_notes_exist=lambda: True)
        for i in range(12):
            history.add_assistant(assistant(f"v{i}", content="z" * 3000))
            history.add_tool_result(ToolCall(f"v{i}", "view_image", {}), ToolResult("x" * 5000, images=[IMG]))
        self.assertTrue(history.compact(4_000_000))
        first = history.messages()
        check_invariant(first)
        self.assertFalse(history.compact(4_000_000))
        history.emergency_compact()
        second = history.messages()
        history.emergency_compact()
        self.assertEqual(second, history.messages())
        self.assertEqual(first[:-6], second[:-6])

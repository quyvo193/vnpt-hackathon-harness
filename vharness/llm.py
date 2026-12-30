"""Chat client for the VNPT gateway: request building, response parsing, and our own retry policy."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
import unicodedata
from collections import deque
from typing import Any

import openai

from .contracts import LLMRequestError, LLMResponse, Settings, ToolCall
from .reader import MODELS_ENV, resolve_model

USE_DEFAULT: Any = object()     # "argument not passed", as opposed to an explicit None (= reasoning off)

_BACKOFF = (2, 4, 8, 16, 20)
_PAUSE_START, _PAUSE_GROWTH, _PAUSE_MAX = 3.0, 1.5, 10.0    # shared pause after a 429
_LOWER_EVERY_SEC = 5.0
_RAISE_EVERY_SEC = 30.0         # without a 429
_PROBE_PATIENCE_SEC = 15.0      # a 429 comes back at once; a probe silent this long stops holding the others
_RATE_LIMIT_CAP_SEC = 300.0     # 429 waiting when the caller gave no time_left
_TRANSIENT_4XX = (408, 409, 425)
_PRO_EFFORTS = ("low", "medium", "xhigh")
_MAX_PLAIN_500_ATTEMPTS = 3
_MIN_REQUEST_TIMEOUT = 5.0
_MIN_RETRY_TIMEOUT = 60.0       # a retry shorter than this cuts off healthy answers, which are still billed
_OVERFLOW = re.compile(
    r"context[ _-]?(length|window|size|limit)|maximum context|token[ _-]?(length|limit)|too many tokens|ngữ cảnh",
    re.IGNORECASE,
)
# An HTTP 500 whose message blames the request: sending it again cannot help.
_BAD_REQUEST_500 = re.compile(
    r"(invalid|unsupported|unrecognized)[\W_]*(request\b|(\w+[\W_]+){0,2}?(param|argument|value|field))"
    r"|\b(param|parameter|argument)\b.{0,40}(invalid|not supported|unsupported)"
    r"|validation|schema|không hợp lệ",
    re.IGNORECASE,
)


# The competition runner reruns a trial based on the class name alone, so these names are load-bearing.
class APIConnectionError(Exception):
    pass


class InternalServerError(Exception):
    pass


class ServiceUnavailableError(Exception):
    pass


class DeadlineExceeded(Exception):
    """The caller's time_left ran out. Deliberately not an infra name.

    `gateway_error` is the last gateway failure behind it (its class name is in INFRA_ERROR_NAMES), or None when
    the gateway was healthy and the request was simply cut off by the deadline.
    """

    def __init__(self, message: str, *, gateway_error: Exception | None = None):
        super().__init__(message)
        self.gateway_error = gateway_error


class _Waiter:      # compared by identity: a waiter must only ever remove its own queue entry
    future: asyncio.Future | None = None


class _Ticket:
    """One admitted request; `epoch` is the number of rate-limit events seen when it was let through."""

    def __init__(self, epoch: int):
        self.epoch = epoch


class AdaptiveLimiter:
    """Process-wide gate for requests: FIFO queue, a shared pause after a 429, then one probe at a time."""

    def __init__(self, start: int, maximum: int, minimum: int = 2):
        self.maximum = max(1, maximum)
        self.minimum = min(max(1, minimum), self.maximum)
        self.limit = min(max(self.minimum, start), self.maximum)
        self.in_flight = 0
        self.paused_until = float("-inf")
        self.closed = False                             # a 429 and no success since
        self.last_rate_limit: Exception | None = None
        self._epoch = 0                                 # rate-limit events so far
        self._consecutive = 0
        self._probe: _Ticket | None = None
        self._probe_since = 0.0
        self._lowered_at = float("-inf")
        self._calm_since: float | None = None           # start of the current 30 s step towards a higher limit
        self._queue: deque[_Waiter] = deque()

    async def acquire(self, clock, sleep, deadline=None) -> _Ticket | None:
        """Take a slot; None (nothing taken) if `deadline` would pass first. Hand the ticket to release().

        `deadline` is a clock value, None, or a function giving one of those: it is asked again at every turn, so
        a waiter whose deadline moved away keeps its place in the queue.
        """
        moving = callable(deadline)
        until = deadline if moving else lambda: deadline
        waiter = _Waiter()
        self._queue.append(waiter)
        try:
            while True:
                now = clock()
                self._recover(now)
                limit = until()
                remaining = None if limit is None else limit - now
                patience = self._probe_since + _PROBE_PATIENCE_SEC - now
                probing = self.closed and self._probe is not None and patience > 0
                if self._queue[0] is waiter and self.in_flight < self.limit and not probing:
                    pause = self.paused_until - now
                    if pause <= 0:
                        self.in_flight += 1
                        ticket = _Ticket(self._epoch)
                        if self.closed:
                            self._probe, self._probe_since = ticket, now
                        return ticket
                    if remaining is not None and pause >= remaining:
                        if not moving or remaining <= 0:
                            return None
                        await sleep(remaining)      # it may have moved by then: the place in the queue is kept
                        continue
                    await sleep(pause)
                    continue
                if remaining is not None and remaining <= 0:
                    return None
                waiter.future = asyncio.get_running_loop().create_future()
                # The head also wakes by itself when the probe runs out of patience.
                expires = probing and self._queue[0] is waiter and (remaining is None or patience < remaining)
                done, _ = await asyncio.wait({waiter.future}, timeout=patience if expires else remaining)
                if not done and not expires:
                    if moving and until() != limit:     # it moved while this one waited
                        continue
                    return None
        finally:    # every exit, cancellation included
            self._queue.remove(waiter)
            self._wake()

    def release(self, ticket: _Ticket) -> None:
        self.in_flight -= 1
        if ticket is self._probe:
            self._probe = None
        self._wake()

    def on_success(self, ticket: _Ticket | None = None) -> None:
        # A request sent before the latest 429 says nothing about whether the window is open again.
        if ticket is None or ticket.epoch == self._epoch:
            self.closed = False
            self._consecutive = 0
            self._wake()

    def on_rate_limit(self, now: float, ticket: _Ticket | None = None, error: Exception | None = None) -> None:
        self._recover(now)
        self._calm_since = now
        self.last_rate_limit = error or self.last_rate_limit
        if ticket is not None and ticket.epoch < self._epoch:
            return      # same burst: it was already in flight when the pause began
        self._epoch += 1
        self.closed = True
        pause = min(_PAUSE_MAX, _PAUSE_START * _PAUSE_GROWTH ** min(self._consecutive, 10))
        self._consecutive += 1
        self.paused_until = max(self.paused_until, now + pause)
        if now - self._lowered_at >= _LOWER_EVERY_SEC:
            self._lowered_at = now
            self.limit = max(self.minimum, self.limit - 1)

    def _recover(self, now: float) -> None:
        if self._calm_since is None:
            self._calm_since = now
        steps = int((now - self._calm_since) // _RAISE_EVERY_SEC)
        if steps > 0:
            self.limit = min(self.maximum, self.limit + steps)
            self._calm_since += steps * _RAISE_EVERY_SEC

    def _wake(self) -> None:
        if self._queue:
            future = self._queue[0].future
            if future is not None and not future.done():
                future.set_result(None)


class _ModelState:
    """What every client of the process knows about one model of a gateway and key (`Settings.fallback_model`).

    One call cannot tell a model that is shut out from one that is busy: under load a call can collect 429s for
    minutes while the other tasks are being answered. Only nobody getting a reply says that.
    """

    def __init__(self):
        self.last_success: float | None = None  # clock value of the latest reply from it, to any client
        self.shut_out = False       # a client gave up on it as the main model, and it has not answered anyone since
        self.refused = False        # tried as the fallback, it rejected the request: not to be tried again


# Keyed by a hash of (base_url, api key); a fallback model in use has one of its own (hash of those and its name).
_limiters: dict[str, AdaptiveLimiter] = {}
_models: dict[str, _ModelState] = {}            # keyed by a hash of (base_url, api key, model name)


def reset_limiters() -> None:
    _limiters.clear()
    _models.clear()


class LLMClient:
    def __init__(self, *, base_url: str, api_key: str, settings: Settings,
                 client=None, sleep=asyncio.sleep, clock=time.monotonic, started_at: float | None = None):
        """`started_at` is the clock value when the task started (defaults to now); `fallback_at_sec` counts from it."""
        self._api_key = api_key
        self._limiter_key = hashlib.sha256(f"{base_url}\0{api_key}".encode()).hexdigest()
        self._fallback_proven = False       # the fallback model has answered this client
        # Model fallback (`Settings.fallback_model`): at most one switch per client, which is one task.
        self.fallback_refused: dict[str, Any] | None = None    # the switch was undone: {"model", "status", "at_sec"}
        self.fallback_used = False
        self.fallback_from = self.fallback_to = ""      # full gateway names, set by the switch
        self.fallback_at_sec: float | None = None       # task time of the switch
        self.fallback_after_sec: float | None = None    # how long the call had been answered with 429s only
        self.rate_limit_hits = 0
        self.wait_sec = 0.0
        self.retries = 0
        self.last_call: dict[str, Any] = {}
        self._settings = settings
        self._client = client if client is not None else openai.AsyncOpenAI(
            base_url=base_url, api_key=api_key, timeout=settings.llm_call_timeout_sec, max_retries=0)
        self._sleep = sleep
        self._clock = clock
        self._started_at = clock() if started_at is None else started_at
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.n_calls = 0

    @property
    def limiter(self) -> AdaptiveLimiter:
        """Shared by all clients of this gateway and key; the first one's settings size it."""
        return self._limiter(self._limiter_key)

    def _limiter(self, key: str) -> AdaptiveLimiter:
        limiter = _limiters.get(key)
        if limiter is None:
            limiter = _limiters[key] = AdaptiveLimiter(
                self._settings.llm_concurrency_start, self._settings.llm_concurrency_max,
                getattr(self._settings, "llm_concurrency_min", 2))
        return limiter

    def _limiter_for(self, model: str) -> AdaptiveLimiter:
        """The gate a request for `model` goes through.

        Requests to the fallback model of a client that switched have a limiter of their own, shared by every such
        client of this gateway and key. The common one is closed by the 429s of the model that is shut out, and
        stays so for the tasks still asking for it: behind it a healthy model would wait in line for their probes.
        """
        if self.fallback_used and model == self.fallback_to:
            return self._limiter(self._model_key(model))
        return self.limiter

    def _model_key(self, model: str) -> str:
        return hashlib.sha256(f"{self._limiter_key}\0{model}".encode()).hexdigest()

    def _state(self, model: str) -> _ModelState:
        key = self._model_key(model)
        state = _models.get(key)
        if state is None:
            state = _models[key] = _ModelState()
        return state

    @property
    def model(self) -> str:
        """The model the main calls go to now: the fallback once it is in use."""
        return self.fallback_to if self.fallback_used else self._settings.model

    def _fallback_target(self) -> str:
        """Full name of the model to fall back to; "" when there is none, it is the main model, or it was used."""
        wanted = (getattr(self._settings, "fallback_model", "") or "").strip()
        if not wanted or self.fallback_used:
            return ""
        target = resolve_model(wanted, self._settings.model, os.environ.get(MODELS_ENV))
        if target == self._settings.model or self.fallback_refused or self._state(target).refused:
            return ""
        return target

    def _fall_back(self, target: str, rate_limited_sec: float, stats: dict) -> None:
        self.fallback_from, self.fallback_to = self._settings.model, target
        self.fallback_used = True
        self.fallback_at_sec = self._clock() - self._started_at
        self.fallback_after_sec = rate_limited_sec
        stats["fallback_to"] = target
        # The next task still asks the main model first, and leaves at its first 429 instead of after the wait.
        self._state(self.fallback_from).shut_out = True

    def _undo_fall_back(self, status: int | None, stats: dict) -> None:
        """The fallback model refused the request before it ever answered this client (no access, unknown name, a
        request it does not take): there is no fallback, here or for any later task. Back to the main model as if
        the setting were off, so that a trial with no reply still ends in the gateway error the runner reruns,
        not in a rejected request that is final."""
        self._state(self.fallback_to).refused = True
        self.fallback_refused = {"model": self.fallback_to, "status": status,
                                 "at_sec": self._clock() - self._started_at}
        self.fallback_used = False
        self.fallback_from = self.fallback_to = ""
        self.fallback_at_sec = self.fallback_after_sec = None
        stats.pop("fallback_to", None)

    async def chat(self, messages: list[dict], *, tools: list[dict] | None = None, tool_choice: str | None = None,
                   model: str | None = None, reasoning_effort=USE_DEFAULT, max_tokens: int | None = None,
                   time_left: float | None = None) -> LLMResponse:
        def build() -> dict:     # again after a switch: the model and the options that depend on its family
            return self._request(messages, tools, tool_choice, model, reasoning_effort, max_tokens)

        start = self._clock()
        stats = {"rate_limit_hits": 0, "wait_sec": 0.0, "retries": 0, "attempts": 0, "duration_sec": 0.0}
        try:
            # Only a call that leaves the model to the client can switch it: a side call names its own.
            raw, sent_to = await self._send(build, time_left, stats, may_fall_back=model is None)
        finally:
            stats["duration_sec"] = self._clock() - start
            self.last_call = stats

        response = _parse(raw, sent_to)
        self.total_prompt_tokens += response.prompt_tokens
        self.total_completion_tokens += response.completion_tokens
        self.n_calls += 1
        return response

    async def _send(self, build, time_left: float | None, stats: dict, may_fall_back: bool = False):
        """Attempt until a well-formed reply, a give-up or the deadline. Returns the reply and the model it is from.

        Model fallback: the client moves to `Settings.fallback_model` for good, and the call goes on there, once
        this call has had nothing but 429s for `Settings.fallback_after_sec` (from the first 429 after its latest
        answer of any other kind) and in that time the main model has not answered any other client of the process
        either. When a client has already left the main model and nobody has heard from it since, the first 429 is
        enough. After the switch everything is as before it; a fallback that is shut out too is waited for just
        the same, and one that refuses the request is given up (`_undo_fall_back`).
        """
        request = build()
        limiter = self._limiter_for(request["model"])
        main = self._state(self._settings.model)
        fallback_after = max(0.0, float(getattr(self._settings, "fallback_after_sec", 0.0) or 0.0))
        fallback = self._fallback_target() if may_fall_back else ""
        rate_since: float | None = None     # start of the current run of 429s, while a switch is still possible
        budget = self._settings.llm_retry_budget_sec
        full_timeout = self._settings.llm_call_timeout_sec
        deadline = None if time_left is None else self._clock() + time_left
        rate_deadline = None        # stands in for `deadline` while retrying 429s without one
        rate_limited = False
        error_sec, error_retries, plain_500 = 0.0, 0, 0     # 5xx/connection trouble only
        last_attempt = False        # set after a full-length timeout
        failure: Exception | None = None

        def out_of_time(cause: Exception | None) -> DeadlineExceeded:
            last = f"; last gateway error: {type(cause).__name__}" if cause else ""
            return DeadlineExceeded(f"no time left for the model call{last}", gateway_error=cause)

        def switch(now: float) -> None:
            nonlocal request, limiter, rate_since, fallback
            if not self.fallback_used:      # else another call of this client got there first
                self._fall_back(fallback, now - rate_since, stats)
            request, rate_since, fallback = build(), None, ""       # once: 429s of the fallback are waited out
            limiter = self._limiter_for(request["model"])

        def switch_at() -> float | None:
            """When this call may leave the main model; it moves on with every reply the model gives anyone."""
            if rate_since is None:
                return None
            if main.shut_out:
                return rate_since
            return max(rate_since, float("-inf") if main.last_success is None else main.last_success) + fallback_after

        def hard_limit() -> float | None:
            return deadline if deadline is not None else rate_deadline if rate_limited else None

        def wait_until() -> float | None:
            # Behind other tasks' probes the next 429 of our own can be minutes away: the queue is left on time.
            limits = [limit for limit in (hard_limit(), switch_at()) if limit is not None]
            return min(limits) if limits else None

        while True:
            wait_start = self._clock()
            try:
                # A mark that can move is handed over as a function, so that the place in the queue is kept.
                ticket = await limiter.acquire(self._clock, self._sleep,
                                               hard_limit() if switch_at() is None else wait_until)
            finally:
                self._waited(stats, self._clock() - wait_start)
            if ticket is None and switch_at() is not None and switch_at() == wait_until():
                # The mark was reached in the queue; if a reply to another client moved it just now, queue again.
                if switch_at() - self._clock() <= 0.01:
                    switch(self._clock())
                continue
            if ticket is None:
                if deadline is None:
                    raise failure from None
                # Starved in the queue by other tasks' 429s counts as the gateway's doing too.
                raise out_of_time(failure or (limiter.last_rate_limit if limiter.closed else None)) from None

            try:
                attempt_start = self._clock()
                time_cap = budget_cap = float("inf")
                if deadline is not None:
                    time_cap = deadline - attempt_start
                    if time_cap <= 0:
                        raise out_of_time(failure)
                if error_retries:       # may run past the retry budget, never past the deadline
                    if time_cap < _MIN_REQUEST_TIMEOUT:
                        raise out_of_time(failure)
                    budget_cap = max(budget - error_sec, _MIN_RETRY_TIMEOUT)
                cap = min(time_cap, budget_cap)
                full_length = cap >= full_timeout
                clipped = not full_length and time_cap <= budget_cap      # cut short by the caller's deadline
                timeout = full_timeout if full_length else max(_MIN_REQUEST_TIMEOUT, cap)
                if stats["attempts"]:
                    stats["retries"] += 1
                    self.retries += 1
                stats["attempts"] += 1
                was_rate_limited, rate_limited = rate_limited, False
                timed_out = refused = False
                previous = failure
                try:
                    # The SDK timeout is per network phase; wait_for bounds the whole request.
                    raw = await asyncio.wait_for(
                        self._client.chat.completions.create(**request, timeout=timeout), timeout)
                    if _is_well_formed(raw):
                        limiter.on_success(ticket)
                        state = self._state(request["model"])
                        state.last_success, state.shut_out = self._clock(), False
                        self._fallback_proven |= self.fallback_used and request["model"] == self.fallback_to
                        return raw, request["model"]
                    failure = InternalServerError("malformed response from gateway: no choices")
                except (openai.APITimeoutError, asyncio.TimeoutError):
                    failure, timed_out = APIConnectionError("request to the gateway timed out"), True
                except openai.APIConnectionError as e:
                    failure = self._scrub(e)
                except UnicodeDecodeError:      # reply body cut inside a UTF-8 character
                    failure = APIConnectionError("reply from the gateway was cut off")
                except openai.APIStatusError as e:
                    status = e.status_code
                    if status == 429:
                        failure, rate_limited = self._scrub(e), True
                        limiter.on_rate_limit(self._clock(), ticket, failure)
                        stats["rate_limit_hits"] += 1
                        self.rate_limit_hits += 1
                        if rate_since is None and fallback:
                            rate_since = self._clock()
                    elif status in _TRANSIENT_4XX:
                        failure = APIConnectionError(self._clean(str(e)))
                    elif status < 500 or (status == 500 and _BAD_REQUEST_500.search(_error_message(e))):
                        refused = (self.fallback_used and not self._fallback_proven
                                   and request["model"] == self.fallback_to)
                        if not refused:
                            raise self._request_error(e) from None
                        self._undo_fall_back(status, stats)
                    elif isinstance(e, openai.InternalServerError):
                        failure = self._scrub(e)
                        plain_500 += status == 500
                    else:
                        failure = ServiceUnavailableError(self._clean(str(e)))
                except (json.JSONDecodeError, openai.APIResponseValidationError):
                    failure = InternalServerError("malformed response from gateway: unreadable body")
            finally:
                limiter.release(ticket)

            if refused:     # by the fallback model: the main one again, with what was known of it (`failure`)
                request, rate_limited = build(), was_rate_limited
                limiter = self._limiter_for(request["model"])
                continue
            now = self._clock()
            cut_off = timed_out and clipped
            if cut_off or (deadline is not None and now >= deadline):
                # Our own cut-off is not a gateway failure: report what came before it.
                raise out_of_time(previous if cut_off else failure) from None
            if rate_limited:        # the limiter's pause is the backoff
                if rate_deadline is None:
                    rate_deadline = now + _RATE_LIMIT_CAP_SEC
                if switch_at() is not None and now >= switch_at():
                    switch(now)
                continue
            rate_since = None       # an answer of another kind: the 429s were not all there is
            delay = _BACKOFF[min(error_retries, len(_BACKOFF) - 1)]
            error_sec += now - attempt_start
            if last_attempt or plain_500 >= _MAX_PLAIN_500_ATTEMPTS or error_sec + delay > budget:
                raise failure from None
            last_attempt = timed_out and full_length
            if deadline is not None and now + delay >= deadline:
                raise out_of_time(failure) from None
            await self._sleep(delay)
            self._waited(stats, self._clock() - now)
            error_sec += delay
            error_retries += 1

    def _waited(self, stats: dict, seconds: float) -> None:
        stats["wait_sec"] += seconds
        self.wait_sec += seconds

    def _request(self, messages, tools, tool_choice, model, reasoning_effort, max_tokens) -> dict:
        settings = self._settings
        model = model or settings.model
        if self.fallback_used and model == self.fallback_from:
            model = self.fallback_to      # also a side call that asks for the main model by name: it is shut out
        request = {
            "model": model,
            "messages": messages,
            "max_tokens": settings.max_tokens if max_tokens is None else max_tokens,
            "temperature": settings.temperature,
            "stream": False,
        }
        if tools is not None:
            request["tools"] = tools
        if tool_choice is not None:
            request["tool_choice"] = tool_choice
        effort = settings.reasoning_effort if reasoning_effort is USE_DEFAULT else reasoning_effort
        if effort is not None:
            if model.endswith("v-pro"):
                request["reasoning_effort"] = effort if effort in _PRO_EFFORTS else "medium"
            elif model.endswith(("v-flash", "v-swift")):
                request["extra_body"] = {"chat_template_kwargs": {"enable_thinking": effort != "low"}}
        return request

    def _clean(self, text: str) -> str:
        return text.replace(self._api_key, "[REDACTED]") if self._api_key else text

    def _scrub(self, error: openai.APIError) -> openai.APIError:
        """Remove the key from an SDK error we re-raise, in case the gateway echoed it back."""
        if self._api_key and self._api_key in f"{error} {error.body}":
            error.message = self._clean(error.message)
            error.args = (error.message,)
            error.body = None
        return error

    def _request_error(self, error: openai.APIStatusError) -> LLMRequestError:
        message = unicodedata.normalize("NFC", str(error))
        code = error.body.get("code") if isinstance(error.body, dict) else None
        overflow = error.status_code == 400 and bool(_OVERFLOW.search(message))
        result = LLMRequestError(self._clean(message), status=error.status_code, context_overflow=overflow)
        result.code = code
        return result


def _error_message(error: openai.APIStatusError) -> str:
    message = error.body.get("message") if isinstance(error.body, dict) else None
    return unicodedata.normalize("NFC", str(message or error))


def _is_well_formed(raw) -> bool:
    choices = getattr(raw, "choices", None)
    return bool(choices) and getattr(choices[0], "message", None) is not None


def _utf8(value):
    """Gateway text made safe to send back: split surrogate pairs are joined, lone surrogates replaced."""
    if isinstance(value, str):
        return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    if isinstance(value, dict):
        return {_utf8(k): _utf8(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_utf8(v) for v in value]
    return value


def _parse_arguments(raw: str) -> dict | None:
    if not raw.strip():
        return {}       # "no arguments", common for tools like finish
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _parse(raw, requested_model: str) -> LLMResponse:
    choice = raw.choices[0]
    msg = choice.message
    reasoning = getattr(msg, "reasoning_content", None)
    if reasoning is None:
        reasoning = (getattr(msg, "model_extra", None) or {}).get("reasoning_content")
    content, reasoning = _utf8(msg.content), _utf8(reasoning)

    calls: list[ToolCall] = []
    wire: list[str] = []        # argument strings as they go into the history
    for i, item in enumerate(getattr(msg, "tool_calls", None) or []):
        function = getattr(item, "function", None)
        if function is None:
            continue
        arguments = _utf8(function.arguments) if isinstance(function.arguments, str) else ""
        parsed = _parse_arguments(arguments)
        try:
            safe = _utf8(parsed)        # "\\udxxx" escapes only turn into surrogates once parsed
        except RecursionError:
            parsed = safe = None
        calls.append(ToolCall(id=_utf8(item.id) or f"call_{i}", name=_utf8(function.name) or "",
                              arguments=safe, raw_arguments=arguments))
        # The history must hold valid, encodable JSON, or the next request could be rejected.
        if safe is None or not arguments.strip():
            wire.append("{}")
        else:
            wire.append(arguments if safe == parsed else json.dumps(safe, ensure_ascii=False))

    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": arguments}}
            for c, arguments in zip(calls, wire)
        ]
    if reasoning is not None:
        message["reasoning_content"] = reasoning

    usage = getattr(raw, "usage", None)
    return LLMResponse(
        id=getattr(raw, "id", None) or "",
        model=getattr(raw, "model", None) or requested_model,
        content=content,
        reasoning=reasoning,
        tool_calls=calls,
        finish_reason=getattr(choice, "finish_reason", None),
        prompt_tokens=getattr(usage, "prompt_tokens", None) or 0,
        completion_tokens=getattr(usage, "completion_tokens", None) or 0,
        message=message,
    )

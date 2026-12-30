"""Shared types of the harness. Every module imports from here; do not redefine these elsewhere.

Owned by the orchestrator: other modules may not change this file without asking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Exception class names Harbor/track2 treat as gateway trouble and rerun in a Round 1 batch.
INFRA_ERROR_NAMES = ("ServiceUnavailableError", "InternalServerError", "APIConnectionError", "RateLimitError")
# File in the container where the toolbox keeps what the model read from each image (`Settings.image_memory`).
IMAGE_NOTES_FILE = "/tmp/vh_image_notes.md"


@dataclass
class Settings:
    """Tunable knobs. Agent kwargs (`track2 run --ak name=value`) override the defaults."""

    # model
    model: str = ""                       # full gateway model name; resolved at run time (prefers ".../v-pro")
    reasoning_effort: str | None = "medium"   # V Pro only: None | "low" | "medium" | "xhigh"
    temperature: float = 0.0
    max_tokens: int = 8192                # per call, includes reasoning tokens
    # time (seconds since run() started; the task is killed by Harbor at 600)
    wrap_up_sec: float = 420.0            # tell the model once to finalise outputs
    deadline_sec: float = 540.0           # start no new model call after this
    tool_deadline_sec: float = 585.0      # tools from the last model reply may run until this
    llm_call_timeout_sec: float = 120.0   # one HTTP request
    llm_retry_budget_sec: float = 150.0   # time one chat() may spend retrying 5xx/connection errors (429 waits are not capped by this)
    llm_concurrency_start: int = 3        # process-wide limit on simultaneous gateway requests; adapts to 429s
    llm_concurrency_min: int = 2
    llm_concurrency_max: int = 8
    fallback_model: str = ""              # e.g. "v-swift": used for the rest of the task once the main model only answers
    #                                       429; a full name or the end of one; "" = off (also off when it is the main model).
    #                                       Off by default: a trial that ends in RateLimitError can be rerun, one that fell back is final
    fallback_after_sec: float = 120.0     # ...for this long within one model call, with no reply from it to any task meanwhile
    shell_timeout_default_sec: int = 60
    shell_timeout_max_sec: int = 180
    progress_nudge_sec: float = 0         # 0 = off; else one reminder at this time to start acting (desktop tasks)
    output_gate_sec: float = 300.0        # 0 = off; from then on, while /app/output is empty, `view_image` is refused
    #                                       (only for tasks with require_output_on_finish)
    max_steps: int = 150
    # context (V Pro and V Swift: 64K tokens for messages + images + tools + reasoning + answer)
    context_budget_tokens: int = 20000    # compact when the last prompt was larger than this (60K tokens/min per key: every resent token costs time)
    tool_output_chars: int = 8000         # one tool result, head + tail kept
    max_images_in_context: int = 4        # an image costs ~1 token per 1,024 pixels
    max_screenshots_in_context: int = 3   # newest `screen` screenshots kept in history; older ones go stale fast
    reasoning_digest_chars: int = 0       # when a reply has no text, keep this much of its reasoning as the text (the model's memory);
    #                                       0 = the agent picks by task kind (History alone treats it as off), negative = off
    reading_digest_chars: int = 1500      # digest size for the reply right after one whose tools delivered data to read (a
    #                                       `view_image` picture, a long `run_shell` output): its reasoning is the reading. 0 = off
    keep_reasoning_in_history: bool = False   # the gateway bills resent reasoning_content as prompt tokens
    briefing_chars: int = 8000            # size cap of the environment briefing appended to the instruction; 0 = off
    # images (`view_image`): remember what was read instead of sending the same picture again
    image_memory: bool = True             # a repeated identical image comes with the model's own note on it and a view counter
    image_note_chars: int = 1500          # kept per image of the reply that followed it (where the model writes what it saw)
    transcribe_images: bool = False       # a second model call transcribes each new image (needs image_memory; never on desktop tasks)
    transcribe_model: str = ""            # empty = the main model
    transcribe_max_tokens: int = 2000
    transcribe_effort: str | None = "low"
    transcribe_timeout_sec: float = 30.0
    transcribe_min_time_left_sec: float = 150.0   # no transcription with less time than this left
    # behaviour
    require_output_on_finish: bool = True  # refuse `finish` while /app/output is empty
    finish_review: bool = False            # one extra model self-review turn before accepting `finish`
    repeat_error_hint: bool = True         # the same bad tool call twice in a row is answered with a way out, not the format again
    raise_infra_errors: bool = True        # re-raise a gateway error only if it persisted to the end AND /app/output is empty
    raise_infra_min_outage_sec: float = 180  # ...and only if no model reply arrived in this many seconds (or ever)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] | None      # None when the model sent invalid JSON
    raw_arguments: str = ""


@dataclass
class LLMResponse:
    id: str                               # response id from the gateway; goes into trajectory.json
    model: str
    content: str | None
    reasoning: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    message: dict[str, Any]               # assistant message to append to the history as-is


@dataclass
class ToolResult:
    text: str                             # what the model reads
    images: list[str] = field(default_factory=list)   # data URLs: "data:image/png;base64,...."
    is_finish: bool = False
    finish_summary: str | None = None


class LLMRequestError(Exception):
    """The gateway rejected the request itself (HTTP 4xx other than 429). Retrying unchanged is pointless."""

    def __init__(self, message: str, *, status: int | None = None, context_overflow: bool = False):
        super().__init__(message)
        self.status = status
        self.context_overflow = context_overflow

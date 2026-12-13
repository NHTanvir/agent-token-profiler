"""Read JSONL agent logs into model steps and tool calls."""

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

CHARS_PER_TOKEN = 4


class LogError(Exception):
    """The log has nothing that can be profiled."""


@dataclass
class Usage:
    """Tokens of one model request. `input` never includes the cached tokens."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0
    estimated: bool = False


@dataclass
class ToolCall:
    id: str | None
    name: str
    arguments: str  # normalised JSON, so equal arguments compare equal
    step: int
    input_tokens: int
    output_tokens: int = 0
    result_after_step: int | None = None  # None while no result was found


@dataclass
class Step:
    """One model request, with everything the model wrote in it."""

    number: int
    message_id: str | None
    context_tokens: int  # estimate of the conversation before this step
    output_tokens: int = 0  # estimate of what the model wrote
    reported: Usage | None = None
    tools: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)  # what was already counted, see add_text

    @property
    def usage(self) -> Usage:
        return self.reported or Usage(self.context_tokens, self.output_tokens, estimated=True)

    def add_text(self, text: str) -> int:
        """Return the new tokens. Lines of one message can repeat a text, or repeat it with more added."""
        for i, old in enumerate(self.texts):
            if old.startswith(text):
                return 0
            if text.startswith(old):
                self.texts[i] = text
                return estimate(text) - estimate(old)
        self.texts.append(text)
        return estimate(text)


@dataclass
class Log:
    steps: list[Step] = field(default_factory=list)
    calls: list[ToolCall] = field(default_factory=list)
    messages: int = 0
    bad_lines: list[int] = field(default_factory=list)
    skipped_lines: int = 0
    duplicate_lines: int = 0
    unmatched_results: int = 0


def estimate(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def as_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def normalise(arguments: Any) -> str:
    """OpenAI logs hold the arguments as a JSON string, Anthropic logs as an object."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):
            return arguments
    return as_json(arguments)


def content_text(content: Any) -> str:
    """The text of a message or tool result. Images and other binary data count as nothing."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(content_text(part) for part in content)
    if isinstance(content, dict):
        for key in ("text", "thinking", "refusal"):
            if isinstance(content.get(key), str):
                return content[key]
        if content.get("type") in ("tool_use", "tool_result"):
            return ""  # counted as a tool call
        if "type" in content and content.keys() & {"source", "image_url", "input_audio", "file", "data"}:
            return ""
    return as_json(content)


def _count(data: dict, key: str) -> int:
    value = data.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def parse_usage(data: Any) -> Usage | None:
    if not isinstance(data, dict):
        return None
    if "prompt_tokens" in data or "completion_tokens" in data:
        # OpenAI counts cached tokens inside prompt_tokens, Anthropic next to input_tokens.
        details = data.get("prompt_tokens_details")
        prompt = _count(data, "prompt_tokens")
        cached = min(prompt, _count(details, "cached_tokens") if isinstance(details, dict) else 0)
        usage = Usage(prompt - cached, _count(data, "completion_tokens"), cached)
    else:
        usage = Usage(
            _count(data, "input_tokens"),
            _count(data, "output_tokens"),
            _count(data, "cache_read_input_tokens"),
            _count(data, "cache_creation_input_tokens"),
        )
    # Some tools write a usage of only zeros when they don't know it.
    return usage if usage.input or usage.output or usage.cache_read or usage.cache_write else None


def _larger(old: Usage | None, new: Usage | None) -> Usage | None:
    """Lines of one message repeat its usage, sometimes with a count that still grows."""
    if old is None or new is None:
        return old or new
    return Usage(
        max(old.input, new.input),
        max(old.output, new.output),
        max(old.cache_read, new.cache_read),
        max(old.cache_write, new.cache_write),
    )


class _Reader:
    def __init__(self) -> None:
        self.log = Log()
        self.context = 0
        self.steps_by_id: dict[str, Step] = {}
        self.calls_by_id: dict[str, ToolCall] = {}  # the latest call, some servers reuse ids
        self.seen_calls: set[tuple[int, str]] = set()
        self.seen_lines: set[str] = set()

    def add(self, record: Any) -> bool:
        """Add one parsed line. False means that it is not a message."""
        if not isinstance(record, dict):
            return False
        message = record.get("message")
        if not isinstance(message, dict):
            message = record
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            return False
        if "content" not in message and "tool_calls" not in message:
            return False
        line_id = record.get("uuid")
        if isinstance(line_id, str):
            # Claude Code gives each line an id. A resumed session can hold copies of old lines.
            if line_id in self.seen_lines:
                self.log.duplicate_lines += 1
                return True
            self.seen_lines.add(line_id)
        self.log.messages += 1
        if role == "assistant":
            usage = parse_usage(message.get("usage")) or parse_usage(record.get("usage"))
            self._assistant(message, usage)
        elif role == "tool":
            self._result(message.get("tool_call_id"), message.get("content"))
        else:
            self.context += estimate(content_text(message.get("content")))
            for block in _blocks(message, "tool_result"):
                self._result(block.get("tool_use_id"), block.get("content"))
        return True

    def _assistant(self, message: dict, usage: Usage | None) -> None:
        if message.get("model") == "<synthetic>":
            # Claude Code writes these itself, for example after an API error. No model was called.
            self.context += estimate(content_text(message.get("content")))
            return
        message_id = message.get("id") if isinstance(message.get("id"), str) else None
        step = self.steps_by_id.get(message_id) if message_id else None
        if step is None:
            step = Step(len(self.log.steps) + 1, message_id, self.context)
            self.log.steps.append(step)
            if message_id:
                self.steps_by_id[message_id] = step
        step.reported = _larger(step.reported, usage)
        content = message.get("content")
        parts = content if isinstance(content, list) else [content]
        written = sum(step.add_text(text) for part in parts if (text := content_text(part)))
        for block in _blocks(message, "tool_use"):
            written += self._call(step, block.get("id"), block.get("name"), block.get("input"))
        tool_calls = message.get("tool_calls")
        for call in tool_calls if isinstance(tool_calls, list) else []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict):
                written += self._call(step, call.get("id"), function.get("name"), function.get("arguments"))
        step.output_tokens += written
        self.context += written

    def _call(self, step: Step, call_id: Any, name: Any, arguments: Any) -> int:
        call_id = call_id if isinstance(call_id, str) else None
        if call_id:
            if (step.number, call_id) in self.seen_calls:
                return 0  # the same call written twice
            self.seen_calls.add((step.number, call_id))
        name = name if isinstance(name, str) and name else "(unnamed)"
        normalised = normalise(arguments)
        tokens = estimate(name + normalised)
        call = ToolCall(call_id, name, normalised, step.number, tokens)
        self.log.calls.append(call)
        step.tools.append(name)
        if call_id:
            self.calls_by_id[call_id] = call
        return tokens

    def _result(self, call_id: Any, content: Any) -> None:
        tokens = estimate(content_text(content))
        call = self.calls_by_id.get(call_id) if isinstance(call_id, str) else None
        if call is None:
            self.log.unmatched_results += 1
        elif call.result_after_step is not None:
            return  # the same result written twice
        else:
            call.output_tokens = tokens
            call.result_after_step = len(self.log.steps)
        self.context += tokens


def _blocks(message: dict, kind: str) -> list[dict]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict) and block.get("type") == kind]


def read_log(lines: Iterable[bytes | str]) -> Log:
    """Read a log. Lines that are not JSON are counted in `bad_lines`, not fatal."""
    reader = _Reader()
    for number, line in enumerate(lines, 1):
        try:
            text = line.decode("utf-8-sig") if isinstance(line, bytes) else line
            if not text.strip():
                continue
            record = json.loads(text)
        except (ValueError, RecursionError):
            reader.log.bad_lines.append(number)
            continue
        if not reader.add(record):
            reader.log.skipped_lines += 1
    if not reader.log.messages:
        raise LogError(f"no usable message found ({len(reader.log.bad_lines)} line(s) are not valid JSON)")
    return reader.log

"""Turn a log into a report: one plain dict that both output formats use."""

from dataclasses import dataclass

from .log import CHARS_PER_TOKEN, Log, ToolCall, Usage

MILLION = 1_000_000


@dataclass(frozen=True)
class Prices:
    """USD per million tokens. Cached tokens without their own price cost as much as input."""

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None

    def cost(self, usage: Usage) -> float:
        read = self.input if self.cache_read is None else self.cache_read
        write = self.input if self.cache_write is None else self.cache_write
        return (
            usage.input * self.input
            + usage.output * self.output
            + usage.cache_read * read
            + usage.cache_write * write
        ) / MILLION


def _share(part: int, whole: int) -> float:
    return round(100 * part / whole, 1) if whole else 0.0


def _usage(usages: list[Usage], prices: Prices | None) -> dict:
    data = {
        "input_tokens": sum(u.input for u in usages),
        "cache_read_tokens": sum(u.cache_read for u in usages),
        "cache_write_tokens": sum(u.cache_write for u in usages),
        "output_tokens": sum(u.output for u in usages),
    }
    data["total_tokens"] = sum(data.values())
    data["estimated"] = any(u.estimated for u in usages)
    if prices:
        data["cost_usd"] = round(sum(prices.cost(u) for u in usages), 6)
    return data


def build_report(log: Log, prices: Prices | None = None, top: int = 10) -> dict:
    """Every tool number is an estimate, because logs give usage per request and not per tool."""
    last = len(log.steps)

    def carried(call: ToolCall) -> int:
        later = 0 if call.result_after_step is None else last - call.result_after_step
        return call.output_tokens * later

    steps = [{"step": step.number, "tools": step.tools, **_usage([step.usage], prices)} for step in log.steps]
    tool_total = sum(call.input_tokens + call.output_tokens for call in log.calls)

    by_name: dict[str, list[ToolCall]] = {}
    by_arguments: dict[tuple[str, str], list[ToolCall]] = {}
    for call in log.calls:
        by_name.setdefault(call.name, []).append(call)
        by_arguments.setdefault((call.name, call.arguments), []).append(call)

    tools = []
    for name, calls in by_name.items():
        tokens_in = sum(call.input_tokens for call in calls)
        tokens_out = sum(call.output_tokens for call in calls)
        tools.append(
            {
                "tool": name,
                "calls": len(calls),
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "share_percent": _share(tokens_in + tokens_out, tool_total),
                "carried_tokens": sum(map(carried, calls)),
                "estimated": True,
            }
        )
    tools.sort(key=lambda tool: (-tool["input_tokens"] - tool["output_tokens"], tool["tool"]))

    outputs = [
        {
            "tool": call.name,
            "step": call.step,
            "arguments": call.arguments,
            "output_tokens": call.output_tokens,
            "carried_tokens": carried(call),
            "estimated": True,
        }
        for call in sorted(log.calls, key=lambda call: -call.output_tokens)
        if call.output_tokens
    ]
    repeats = [
        {
            "tool": name,
            "arguments": arguments,
            "calls": len(calls),
            "steps": [call.step for call in calls],
            "wasted_tokens": sum(call.input_tokens + call.output_tokens for call in calls[1:]),
            "estimated": True,
        }
        for (name, arguments), calls in by_arguments.items()
        if len(calls) > 1
    ]
    repeats.sort(key=lambda repeat: -repeat["wasted_tokens"])

    return {
        "schema_version": 1,
        "estimate_method": f"characters / {CHARS_PER_TOKEN}",
        "log": {
            "messages": log.messages,
            "bad_lines": len(log.bad_lines),
            "bad_line_numbers": log.bad_lines[:20],
            "skipped_lines": log.skipped_lines,
            "duplicate_lines": log.duplicate_lines,
            "unmatched_tool_results": log.unmatched_results,
            "calls_without_result": sum(call.result_after_step is None for call in log.calls),
        },
        "totals": {
            "steps": last,
            "steps_with_reported_usage": sum(step.reported is not None for step in log.steps),
            "tool_calls": len(log.calls),
            **_usage([step.usage for step in log.steps], prices),
        },
        "tool_totals": {
            "tokens": tool_total,
            "carried_tokens": sum(map(carried, log.calls)),
            "wasted_by_repeats": sum(repeat["wasted_tokens"] for repeat in repeats),
            "estimated": True,
        },
        # The log order is lost here on purpose: the most expensive steps come first.
        "steps": sorted(steps, key=lambda step: (-step.get("cost_usd", 0), -step["total_tokens"]))[:top],
        "tools": tools[:top],
        "biggest_outputs": outputs[:top],
        "repeated_calls": repeats[:top],
    }

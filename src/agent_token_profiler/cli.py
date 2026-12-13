"""Show which steps and tool calls of an agent run use the most tokens and money."""

import argparse
import json
import math
import sys

from . import __version__
from .log import LogError, read_log
from .report import Prices, build_report


def _printable(text: str, width: int = 0) -> str:
    """Names and arguments come from the log, so they may hold terminal codes."""
    text = "".join(char if char.isprintable() else f"\\x{ord(char):02x}" for char in text)
    return text[: width - 3] + "..." if width and len(text) > width else text


def _number(tokens: int, estimated: bool) -> str:
    return f"{'~' if estimated else ''}{tokens:,}"


def _table(headers: list[str], rows: list[list[str]], left: int = 1) -> list[str]:
    """Text columns first (`left` of them), then numbers aligned to the right."""
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    lines = []
    for row in [headers, *rows]:
        cells = [
            cell.ljust(width) if i < left else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        ]
        lines.append("  " + "  ".join(cells).rstrip())
    return lines


def _usage_cells(data: dict) -> list[str]:
    keys = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
    return [_number(data[key], data["estimated"]) for key in keys] + _cost_cell(data)


def _cost_cell(data: dict) -> list[str]:
    if "cost_usd" not in data:
        return []
    return [f"{'~' if data['estimated'] else ''}${data['cost_usd']:.4f}"]


def as_text(report: dict) -> str:
    log, totals, tool_totals = report["log"], report["totals"], report["tool_totals"]
    cost = ["cost"] if "cost_usd" in totals else []
    usage_headers = ["input", "cache read", "cache write", "output", *cost]
    reported = totals["steps_with_reported_usage"]
    lines = [
        f"{log['messages']} messages, {totals['steps']} model steps, {totals['tool_calls']} tool calls",
        f"Usage: reported by the log for {reported} of {totals['steps']} steps",
        f"~ marks an estimate ({report['estimate_method']}), not a real token count",
        "",
        "TOTAL TOKENS",
        *_table(usage_headers, [_usage_cells(totals)], left=0),
    ]
    if report["steps"]:
        rows = [
            [str(step["step"]), _printable(", ".join(step["tools"]) or "-", 40), *_usage_cells(step)]
            for step in report["steps"]
        ]
        lines += ["", f"BIGGEST STEPS ({len(rows)} of {totals['steps']})"]
        lines += _table(["step", "tools called", *usage_headers], rows, left=2)
    if report["tools"]:
        rows = [
            [
                _printable(tool["tool"], 40),
                str(tool["calls"]),
                _number(tool["input_tokens"], True),
                _number(tool["output_tokens"], True),
                f"~{tool['share_percent']:.1f}%",
                _number(tool["carried_tokens"], True),
            ]
            for tool in report["tools"]
        ]
        lines += ["", "TOOLS (estimates)"]
        lines += _table(["tool", "calls", "input", "output", "share", "carried"], rows)
    if report["biggest_outputs"]:
        rows = [
            [
                _printable(item["tool"], 30),
                _printable(item["arguments"], 50),
                str(item["step"]),
                _number(item["output_tokens"], True),
                _number(item["carried_tokens"], True),
            ]
            for item in report["biggest_outputs"]
        ]
        lines += ["", "BIGGEST TOOL OUTPUTS (estimates)"]
        lines += _table(["tool", "arguments", "step", "output", "carried"], rows, left=2)
    if report["repeated_calls"]:
        rows = [
            [
                _printable(item["tool"], 30),
                _printable(item["arguments"], 50),
                str(item["calls"]),
                _number(item["wasted_tokens"], True),
            ]
            for item in report["repeated_calls"]
        ]
        wasted = _number(tool_totals["wasted_by_repeats"], True)
        lines += ["", f"REPEATED CALLS (estimates, {wasted} tokens wasted in total)"]
        lines += _table(["tool", "arguments", "calls", "wasted"], rows, left=2)
    notes = []
    if log["bad_lines"]:
        numbers = ", ".join(map(str, log["bad_line_numbers"][:5]))
        more = ", ..." if log["bad_lines"] > 5 else ""
        notes.append(f"{log['bad_lines']} bad line(s) skipped, not valid JSON: line {numbers}{more}")
    if log["skipped_lines"]:
        notes.append(f"{log['skipped_lines']} line(s) skipped, not a message")
    if log["duplicate_lines"]:
        notes.append(f"{log['duplicate_lines']} line(s) skipped, copy of an earlier line")
    if log["unmatched_tool_results"]:
        notes.append(f"{log['unmatched_tool_results']} tool result(s) without a matching call")
    if log["calls_without_result"]:
        notes.append(f"{log['calls_without_result']} tool call(s) without a result")
    if notes:
        lines += ["", "NOTES", *(f"  {note}" for note in notes)]
    return "\n".join(lines)


def _price(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be 0 or more")
    return value


def _top(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-token-profiler", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("file", help="JSONL log, or - for stdin")
    parser.add_argument("--top", type=_top, default=10, metavar="N", help="rows per table (default: 10)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    prices = parser.add_argument_group("prices", "USD per million tokens. Without them no cost is shown.")
    prices.add_argument("--input-price", type=_price, metavar="USD")
    prices.add_argument("--output-price", type=_price, metavar="USD")
    prices.add_argument("--cache-read-price", type=_price, metavar="USD", help="default: the input price")
    prices.add_argument("--cache-write-price", type=_price, metavar="USD", help="default: the input price")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    given = (args.input_price, args.output_price, args.cache_read_price, args.cache_write_price)
    prices = None
    if any(price is not None for price in given):
        if args.input_price is None or args.output_price is None:
            parser.error("a cost needs both --input-price and --output-price")
        prices = Prices(*given)
    try:
        if args.file == "-":
            log = read_log(sys.stdin.buffer)
        else:
            with open(args.file, "rb") as file:
                log = read_log(file)
    except (OSError, LogError) as error:
        reason = error.strerror if isinstance(error, OSError) and error.strerror else str(error)
        print(f"error: {_printable(args.file)}: {_printable(reason)}", file=sys.stderr)
        return 2
    report = build_report(log, prices, args.top)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")  # names may not fit the terminal's encoding
    # ASCII JSON keeps control characters and broken surrogates escaped.
    print(json.dumps(report, indent=2) if args.json else as_text(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())

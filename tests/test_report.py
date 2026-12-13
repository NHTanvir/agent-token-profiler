import json

import pytest

from agent_token_profiler import Prices, build_report, read_log


def call(step, call_id, output, name="read", **arguments):
    block = {"type": "tool_use", "id": call_id, "name": name, "input": arguments}
    usage = {
        "input_tokens": 100 * step,
        "output_tokens": 10,
        "cache_read_input_tokens": 1000,
        "cache_creation_input_tokens": 200,
    }
    return [
        {"role": "assistant", "id": f"m{step}", "content": [block], "usage": usage},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}]},
    ]


def report(*parts, **options):
    return build_report(read_log(json.dumps(line) for part in parts for line in part), **options)


def test_carried_counts_only_later_steps():
    data = report(call(1, "a", "x" * 40), call(2, "b", "x" * 80, "search"), call(3, "c", "x" * 400, "list"))
    assert {tool["tool"]: tool["carried_tokens"] for tool in data["tools"]} == {
        "read": 20,
        "search": 20,
        "list": 0,
    }
    assert data["tool_totals"]["carried_tokens"] == 40


def test_repeated_calls_ignore_key_order():
    data = report(
        call(1, "a", "x" * 40, a=1, b=2), call(2, "b", "x" * 40, b=2, a=1), call(3, "c", "x" * 40, a=1, b=3)
    )
    (repeat,) = data["repeated_calls"]
    assert (repeat["calls"], repeat["steps"]) == (2, [1, 2])
    # read{"a":1,"b":2} has 17 characters, so 5 tokens, and the output has 10
    assert repeat["wasted_tokens"] == data["tool_totals"]["wasted_by_repeats"] == 15


def test_cost_bills_each_token_once():
    parts = call(1, "a", "x")
    totals = report(parts, prices=Prices(10, 20, 1, 12.5))["totals"]
    assert totals["cost_usd"] == pytest.approx((100 * 10 + 10 * 20 + 1000 * 1 + 200 * 12.5) / 1e6)
    # without cache prices the cached tokens cost as much as input
    assert report(parts, prices=Prices(10, 20))["totals"]["cost_usd"] == pytest.approx(0.0132)
    assert "cost_usd" not in report(parts)["totals"]


def test_top_limits_tables_but_not_totals():
    data = report(call(1, "a", "x" * 40), call(2, "b", "x" * 80, "search"), top=1)
    assert [step["step"] for step in data["steps"]] == [2]
    assert [tool["tool"] for tool in data["tools"]] == ["search"]
    assert (data["totals"]["steps"], data["totals"]["input_tokens"]) == (2, 300)


def test_estimates_are_labelled():
    data = report(call(1, "a", "x" * 40))
    assert data["totals"]["estimated"] is False
    assert data["tools"][0]["estimated"] and data["biggest_outputs"][0]["estimated"]
    mixed = report(call(1, "a", "x" * 40), [{"role": "assistant", "content": "done"}])
    assert mixed["totals"]["estimated"] is True

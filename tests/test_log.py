import json

import pytest

from agent_token_profiler import LogError, read_log


def log(*records):
    return read_log(record if isinstance(record, str) else json.dumps(record) for record in records)


def assistant(*blocks, **extra):
    return {"role": "assistant", "content": list(blocks), **extra}


def use(call_id, name="read", **arguments):
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def result(call_id, content):
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": content}]}


def test_anthropic_messages_are_estimated_without_usage():
    data = log({"role": "user", "content": "x" * 10}, assistant(use("a", path="a")), result("a", "y" * 40))
    call = data.calls[0]
    # read{"path":"a"} has 16 characters
    assert (call.name, call.input_tokens, call.output_tokens) == ("read", 4, 10)
    usage = data.steps[0].usage
    assert (usage.input, usage.output, usage.estimated) == (3, 4, True)


def test_later_steps_send_the_whole_conversation_again():
    data = log(
        assistant(use("a", path="a")), result("a", "y" * 40), assistant({"type": "text", "text": "ok"})
    )
    assert [step.usage.input for step in data.steps] == [0, 14]


def test_usage_of_a_message_id_counts_once():
    def line(block, output):
        message = assistant(block, id="m1", usage={"input_tokens": 5, "output_tokens": output})
        return {"type": "assistant", "message": message}

    data = log(line({"type": "text", "text": "hi"}, 2), line(use("a"), 30), line(use("b"), 30))
    assert len(data.steps) == 1
    usage = data.steps[0].usage
    assert (usage.input, usage.output, usage.estimated) == (5, 30, False)
    assert data.steps[0].tools == ["read", "read"]


def test_copied_lines_change_nothing():
    """A resumed session repeats old lines: same uuid, or a new uuid but the same message and call ids."""
    records = [
        {"uuid": "1", "message": {"role": "user", "content": "x" * 40}},
        {"uuid": "2", "message": assistant({"type": "text", "text": "y" * 40}, use("a"), id="m1")},
        {"uuid": "3", "message": result("a", "z" * 40), "toolUseResult": "z" * 40},
        {"uuid": "4", "message": assistant({"type": "text", "text": "done"}, id="m2")},
    ]
    once, twice = log(*records), log(*records, *records)
    assert twice.duplicate_lines == 4
    assert (twice.steps, twice.calls, twice.messages) == (once.steps, once.calls, once.messages)
    new_uuids = log(*records, *({**record, "uuid": f"new{i}"} for i, record in enumerate(records[1:])))
    assert (new_uuids.steps, new_uuids.calls) == (once.steps, once.calls)


def test_streamed_copies_of_a_message_are_estimated_once():
    texts = ["x" * 8, "x" * 20, "x" * 40, "x" * 40]
    data = log(*(assistant({"type": "text", "text": text}, use("a"), id="m1") for text in texts))
    # 10 tokens of text and 2 for read{}
    assert [step.output_tokens for step in data.steps] == [12]
    assert len(data.calls) == 1


def test_reused_call_ids_are_different_calls():
    data = log(
        assistant(use("call_0", path="a")),
        result("call_0", "x" * 40),
        assistant(use("call_0", path="b")),
        result("call_0", "x" * 80),
    )
    assert [(call.step, call.output_tokens) for call in data.calls] == [(1, 10), (2, 20)]


def test_synthetic_messages_are_not_model_steps():
    usage = {"input_tokens": 0, "output_tokens": 0}
    data = log(
        assistant({"type": "text", "text": "hi"}, id="m1", usage={"input_tokens": 9, "output_tokens": 1}),
        assistant({"type": "text", "text": "API Error"}, id="m2", model="<synthetic>", usage=usage),
    )
    assert len(data.steps) == 1
    assert not data.steps[0].usage.estimated


def test_openai_chat():
    function = {"name": "read", "arguments": '{"b": 1, "a": 2}'}
    usage = {"prompt_tokens": 100, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 80}}
    data = log(
        {"role": "system", "content": "Be short."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "c", "function": function}],
            "usage": usage,
        },
        {"role": "tool", "tool_call_id": "c", "content": "z" * 8},
    )
    assert data.calls[0].arguments == '{"a":2,"b":1}'
    assert data.calls[0].output_tokens == 2
    usage = data.steps[0].usage
    # cached tokens are part of prompt_tokens, so they must be taken out of the input
    assert (usage.input, usage.cache_read, usage.output) == (20, 80, 7)


def test_usage_with_only_zeros_is_not_trusted():
    data = log(assistant({"type": "text", "text": "x" * 8}, usage={"input_tokens": 0, "output_tokens": 0}))
    assert data.steps[0].usage.estimated
    assert data.steps[0].usage.output == 2


def test_bad_and_odd_lines_are_counted():
    data = log("{broken", "", "[]", {"type": "summary"}, "[" * 100_000, {"role": "user", "content": "hi"})
    assert (data.bad_lines, data.skipped_lines, data.messages) == ([1, 5], 2, 1)


def test_odd_values_do_not_crash():
    data = log(
        assistant(use(None, name=None), {"type": "tool_use"}, 5, usage={"input_tokens": "many"}),
        {"role": "assistant", "content": None, "tool_calls": [None, {"function": {"arguments": "{oops"}}]},
        {"role": "tool", "content": {"type": "image", "source": {"data": "A" * 4000}}},
    )
    assert [call.name for call in data.calls] == ["(unnamed)"] * 3
    assert data.unmatched_results == 1


def test_images_are_not_counted_as_text():
    image = {"type": "image", "source": {"type": "base64", "data": "A" * 4000}}
    data = log(assistant(use("a")), result("a", [image, {"type": "text", "text": "four"}]))
    assert data.calls[0].output_tokens == 1


def test_no_message():
    with pytest.raises(LogError, match=r"1 line\(s\) are not valid JSON"):
        log("nope", {"type": "summary"})

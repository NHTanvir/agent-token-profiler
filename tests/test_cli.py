import json
from pathlib import Path

import pytest

from agent_token_profiler.cli import main

EXAMPLE = str(Path(__file__).parent.parent / "examples" / "run.jsonl")


def test_text(capsys):
    assert main([EXAMPLE, "--top", "2"]) == 0
    out = capsys.readouterr().out
    assert "16 messages, 6 model steps, 6 tool calls" in out
    assert "Usage: reported by the log for 6 of 6 steps" in out
    assert "REPEATED CALLS" in out
    assert "$" not in out


def test_json_with_cost(capsys):
    assert main([EXAMPLE, "--json", "--input-price", "2", "--output-price", "4"]) == 0
    report = json.loads(capsys.readouterr().out)
    # 52 input, 341 output, 21250 read from the cache, 6020 written to it
    assert report["totals"]["total_tokens"] == 52 + 341 + 21250 + 6020
    assert report["totals"]["cost_usd"] == pytest.approx((27322 * 2 + 341 * 4) / 1e6)


def test_control_characters_are_escaped(tmp_path, capsys):
    block = {"type": "tool_use", "id": "a", "name": "bad\x1b[31m\nname", "input": {"x": "\x9b2J\ud800"}}
    result = {"type": "tool_result", "tool_use_id": "a", "content": "text"}
    path = tmp_path / "run.jsonl"
    lines = [{"role": "assistant", "content": [block]}, {"role": "user", "content": [result]}]
    path.write_text("\n".join(map(json.dumps, lines)))
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "bad\\x1b[31m\\x0aname" in out
    assert "\x1b" not in out and "\x9b" not in out
    assert main([str(path), "--json"]) == 0
    assert capsys.readouterr().out.isascii()


@pytest.mark.parametrize("content", ["", "not json\n", '{"type": "summary"}\n'])
def test_file_without_messages(tmp_path, capsys, content):
    path = tmp_path / "run.jsonl"
    path.write_text(content)
    assert main([str(path)]) == 2
    assert "no usable message" in capsys.readouterr().err


def test_missing_file_and_wrong_options(tmp_path, capsys):
    assert main([str(tmp_path / "none.jsonl")]) == 2
    for options in (
        ["--input-price", "3"],
        ["--cache-read-price", "1"],
        ["--top", "0"],
        ["--input-price", "nan"],
    ):
        with pytest.raises(SystemExit) as error:
            main([EXAMPLE, *options])
        assert error.value.code == 2


def test_bad_lines_are_reported(tmp_path, capsys):
    path = tmp_path / "run.jsonl"
    path.write_bytes(b'{"role": "assistant", "content": "hi"}\n\xff\xfe\n{"cut off')
    assert main([str(path)]) == 0
    assert "2 bad line(s) skipped, not valid JSON: line 2, 3" in capsys.readouterr().out

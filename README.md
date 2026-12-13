# agent-token-profiler

[![CI](https://github.com/NHTanvir/agent-token-profiler/actions/workflows/ci.yml/badge.svg)](https://github.com/NHTanvir/agent-token-profiler/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

agent-token-profiler is a Python CLI that reads agent run logs and shows which steps and tool calls use the most tokens and money.

It is for finding out why a run got expensive: a tool that returns too much text, or the same call made again and again. It runs offline and has no dependencies.

## Install

```bash
pip install git+https://github.com/NHTanvir/agent-token-profiler
```

## Use

```bash
agent-token-profiler run.jsonl             # text report
agent-token-profiler run.jsonl --top 3     # fewer rows per table (default: 10)
agent-token-profiler run.jsonl --json      # for other tools
cat run.jsonl | agent-token-profiler -     # from stdin
```

The log is JSONL, one message per line, in one of these shapes:

- Anthropic messages with `tool_use` and `tool_result` blocks, also wrapped as `{"type": "assistant", "message": {...}}` like in Claude Code session logs
- OpenAI chat messages with `tool_calls` and `role: "tool"`

### Example

[examples/run.jsonl](examples/run.jsonl) is made up, and so are the prices here. Use the prices of your own model.

```console
$ agent-token-profiler examples/run.jsonl --top 3 --input-price 3 --output-price 15 --cache-read-price 0.3 --cache-write-price 3.75
16 messages, 6 model steps, 6 tool calls
Usage: reported by the log for 6 of 6 steps
~ marks an estimate (characters / 4), not a real token count

TOTAL TOKENS
  input  cache read  cache write  output     cost
     52      21,250        6,020     341  $0.0342

BIGGEST STEPS (3 of 6)
  step  tools called          input  cache read  cache write  output     cost
  1     read_file, run_tests     12           0        2,400      95  $0.0105
  2     search                    8       2,400        1,750      40  $0.0079
  4     edit_file                 8       4,210          980      88  $0.0063

TOOLS (estimates)
  tool       calls  input  output   share  carried
  run_tests      2    ~14  ~1,252  ~51.1%   ~3,768
  read_file      2    ~14  ~1,156  ~47.2%   ~4,624
  edit_file      1    ~22      ~4   ~1.0%       ~8

BIGGEST TOOL OUTPUTS (estimates)
  tool       arguments           step  output  carried
  run_tests  {"path":"tests"}       1    ~629   ~3,145
  run_tests  {"path":"tests"}       5    ~623     ~623
  read_file  {"path":"shop.py"}     1    ~578   ~2,890

REPEATED CALLS (estimates, ~1,215 tokens wasted in total)
  tool       arguments           calls  wasted
  run_tests  {"path":"tests"}        2    ~630
  read_file  {"path":"shop.py"}      2    ~585

NOTES
  1 line(s) skipped, not a message
```

## What the numbers mean

- **Real or estimated:** if the log has a `usage` for a step, those numbers are used. A message id that is on several lines counts once, and so do copied lines in a resumed session. Without `usage`, the number is characters / 4. Every estimate has a `~` in the text and `"estimated": true` in the JSON.
- **Tools are always estimates**, because logs report usage per model request and not per tool. The share is the part of all tool tokens, not of the whole run.
- **Carried** is the output of a tool times the number of model steps after it. A tool output stays in the conversation, so it is sent again on every later step. Read it as an upper estimate: prompt caching makes the repeated tokens cheaper, and compaction removes them from the conversation.
- **Repeated calls** have the same tool and the same arguments; spaces and key order don't matter. All calls after the first count as wasted. Some repeats are useful, like running the tests again after a change.

## Cost

Cost is shown only if you give `--input-price` and `--output-price`, in USD per million tokens. No prices are built in. `--cache-read-price` and `--cache-write-price` are optional; without them, cached tokens cost as much as input. Each token is billed once, also in OpenAI logs, where `prompt_tokens` includes the cached ones.

## Exit codes

| Exit code | Meaning |
|---|---|
| 0 | Report printed. Bad lines are skipped and listed under NOTES |
| 2 | The file can't be read or has no usable message, or wrong options |

## Limits

- Characters / 4 is a rough rule for English text. It can be far off for code or other languages.
- Images and other binary content count as 0 in estimates.
- Estimates can't see a system prompt or tool definitions that are not in the log, and they don't notice compaction.
- Copies are found by message id, call id and line `uuid`. A log without these ids that repeats its lines is counted twice.
- All lines of a file are treated as one conversation. If a log mixes in subagents, the carried numbers are too high.
- One price set per run, so a log with several models gets a wrong cost.
- The OpenAI Responses API format is not supported.
- Tested only with made-up logs in these formats, not with real sessions.
- Arguments of tool calls are printed in the report. Check it for secrets before you share it.

## Contributing

```bash
pip install -e ".[dev]"
pytest && ruff check .
```

## License

MIT

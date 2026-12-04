# NewsGrepAgent

NewsGrepAgent is a minimal agent project scaffold with explicit boundaries
between agent behavior and harness execution.

The default CLI uses an offline demo tool. It does not fetch live news and does
not require model credentials.

## Project layout

```text
src/newsgrep_agent/
  agent/       Domain decisions, prompts, and tool contracts
  harness/     Run loop, tool execution, and failure isolation
  cli.py       Command-line entry point
  config.py    Environment-backed runtime settings
tests/
  test_smoke.py
```

The dependency direction is:

```text
cli -> harness -> agent
             \-> tools
```

The agent decides whether to call a tool or return a final answer. The harness
owns execution, step limits, and observation handling. New models or tools can
be wired in without changing the run loop.

## Quick start with uv

```bash
uv sync --extra dev
uv run newsgrep-agent "artificial intelligence regulation"
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Quick start with venv

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
newsgrep-agent "artificial intelligence regulation"
pytest
ruff check .
ruff format --check .
```

## Configuration

Runtime settings are read from environment variables:

```bash
export NEWSGREP_MAX_STEPS=4
newsgrep-agent "agent evaluation"
```

See `.env.example` for the supported variable. The project does not load `.env`
automatically; `uv run --env-file .env ...` can be used when appropriate.

## Extension points

1. Replace `DemoNewsTool` with a real news provider that implements `Tool`.
2. Add model-backed decisions by implementing `Agent.next_action`.
3. Add tracing or persistence inside `harness/` without changing agent domain
   logic.

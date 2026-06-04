# Contributing to VIORA

## Setup

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e . pytest ruff black
cp .env.example .env
```

## Tests

```bash
pytest tests/ -v
```

Vision tests mock Groq and OpenCV — no API keys required for CI.

## Guidelines

- Match existing module layout (`ai_agent.py`, `tools.py`, `viora/`).
- Add tests for new tools or agent behaviors.
- Update `CHANGELOG.md` for user-facing changes.

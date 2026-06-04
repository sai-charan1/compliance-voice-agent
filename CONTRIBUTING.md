# Contributing

## Run tests (no API keys)

```bash
pip install pytest
pytest tests/ -v
```

## Terminal demo

```bash
python simulate.py
```

## Guidelines

- Routing logic changes must include tests in `tests/test_agent.py`.
- Keep `prompts.py` isolated from business logic for auditability.
- Document latency-impacting changes in `README.md`.

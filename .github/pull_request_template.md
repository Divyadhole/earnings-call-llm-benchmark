<!-- Thanks for the PR. Please fill this in. -->

## Summary

<!-- One or two sentences on what this changes and why. -->

## Layer touched

- [ ] Layer A — extraction benchmark (schemas, prompts, models, evals)
- [ ] Layer B — agentic analyst (graph, toolbelt, verifier, agent evals)
- [ ] Layer C — classical ML (features, models, MLflow, Evidently)
- [ ] Warehouse / dbt
- [ ] Dashboard
- [ ] Docs / tooling / CI

## Checks

- [ ] `pytest -v` passes locally
- [ ] `ruff check src tests` passes
- [ ] Added or updated tests for the change
- [ ] For a new LLM: pinned to a dated version in `models/registry.py`
- [ ] For a new Tier-A row: round-trips through `earnings-bench validate`
- [ ] For a new ML component: logs to MLflow via `ml/mlflow_utils.py`

## Scope confirmation

- [ ] Doesn't grow the agent toolbelt past 6 tools (or retires one)
- [ ] Doesn't add a deep model
- [ ] Doesn't grow the agent eval set past 50 questions

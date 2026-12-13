# Contributing

Thanks for taking a look. This project is deliberately scoped — see the
[methodology](docs/methodology.md) for the pre-registered hypotheses — but PRs
that improve the benchmark, extend the universe, or sharpen the ML models are
welcome.

## Dev setup

```bash
git clone https://github.com/Divyadhole/earnings-call-llm-benchmark
cd earnings-call-llm-benchmark
pip install -e ".[dev]"
make hooks-install   # one-time pre-commit setup
pytest -v
```

The default `.[dev]` install is enough for the test suite and the schema /
scoring / RAG chunking modules. For the fuller surface:

```bash
pip install -e ".[dev,dbt,llm,agent,ml]"
```

## Before you open a PR

1. `pytest -v` passes
2. `ruff check src tests` passes
3. A new feature comes with a test
4. A new LLM in `models/registry.py` is pinned to a dated version
5. A new Tier-A reconciliation round-trips through the Pydantic validator:
   ```bash
   earnings-bench validate <csv> --ticker <T> --year <Y> --quarter <Q> --call-date <YYYY-MM-DD>
   ```

## What belongs where

| You want to change… | Edit this |
|---|---|
| The extraction schema | `src/earnings_bench/schemas/extraction.py` + add a Tier-A column if needed |
| A prompt strategy | `src/earnings_bench/prompts/<name>.py` |
| An LLM in the grid | `src/earnings_bench/models/registry.py` (always pin a dated version) |
| The agent state or tool belt | `src/earnings_bench/agent/{state,toolbelt,graph}.py` |
| An ML model | `src/earnings_bench/ml/<name>.py` + log to MLflow via `ml/mlflow_utils.py` |
| A dashboard page | `src/earnings_bench/dashboard/pages/<N>_<Name>.py` |
| dbt models | `dbt_project/models/{staging,marts}/<name>.sql` + its schema test |

## Benchmark reproducibility rules

- LLM model ids in `models/registry.py` are **pinned to a dated version**.
  Bumping a version is treated as a new benchmark release and tagged.
- ML model seeds are **frozen** in each module. No "random seed of the week".
- dbt `manifest.json` is committed per release tag so a stale clone still
  reproduces the same marts.
- `make reproduce` from a fresh clone regenerates every dashboard figure.

## Issues

Please use the issue templates in `.github/ISSUE_TEMPLATE/`. Bug reports with
the failing command and its exact output get fixed fastest.

## Scope guardrails (from the project spec)

Keep in mind when proposing changes:

- Agent toolbelt is capped at **6 tools** — adding one means retiring one.
- No deep models. XGBoost + ridge is the project's ML surface.
- Agent eval set is **50 questions** — do not grow it mid-build.
- Ship Layer A even if B and C are empty. B and C are additive.

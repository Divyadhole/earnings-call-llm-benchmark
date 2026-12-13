.PHONY: install install-all test lint format dbt-run dbt-test universe \
        dashboard reproduce drift-report launch-check clean

install:
	pip install -e ".[dev]"

install-all:
	pip install -e ".[dev,dbt,llm,agent,ml]"

test:
	pytest -v

lint:
	ruff check src tests
	mypy src

format:
	ruff format src tests
	ruff check --fix src tests

hooks-install:
	pip install pre-commit
	pre-commit install

hooks-run:
	pre-commit run --all-files

universe:
	python -m earnings_bench.ingest.universe

tier-a-batch:
	python scripts/make_reconciliation_batch.py

dbt-run:
	cd dbt_project && dbt seed && dbt run

dbt-test:
	cd dbt_project && dbt test

dashboard:
	streamlit run src/earnings_bench/dashboard/app.py

drift-report:
	python -c "from earnings_bench.ml.evidently_reports import quarterly_drift_report; print('Call with (reference, current) DataFrames.')"

reproduce: install-all dbt-run test
	@echo "Reproduction target — extend to run benchmark + agent eval + ML training."

launch-check:
	bash scripts/launch.sh

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	rm -rf dbt_project/target dbt_project/dbt_packages dbt_project/logs

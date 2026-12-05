#!/usr/bin/env bash
# Launch checklist — run from repo root.
# Verifies the pieces that must be live before the blog post goes out.
set -euo pipefail

echo "== Earnings Call LLM Benchmark — launch checklist =="

fail=0

check() {
    if [[ -e "$1" ]]; then
        echo "  OK   $1"
    else
        echo "  MISS $1"
        fail=1
    fi
}

echo "-- Benchmark artifacts --"
check data/benchmark_runs/latest.csv
check data/ground_truth
check reports/evidently

echo "-- Agent eval --"
check data/agent_eval/questions.jsonl
check data/agent_eval/latest_report.csv

echo "-- Docs + launch --"
check README.md
check docs/methodology.md
check docs/configuration.md
check docs/blog_post.md

echo "-- CI + tests --"
pytest -q || fail=1
ruff check src tests || fail=1

if [[ $fail -eq 0 ]]; then
    echo ""
    echo "All checks passed. Ready to ship."
else
    echo ""
    echo "Some checks failed. Fix before launching." >&2
    exit 1
fi

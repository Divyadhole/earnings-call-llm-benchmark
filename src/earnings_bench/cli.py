"""Command-line entry point.

W1:  universe, template, validate
W2:  fetch, run-benchmark, report
W3:  train-price-direction, train-hedge, fit-topics, drift-report
W4:  run-agent, eval-agent
"""

from __future__ import annotations

from pathlib import Path

import click

from earnings_bench.ingest.universe import get_by_sector, get_universe
from earnings_bench.reconciliation.tier_a import (
    load_reconciliation,
    make_reconciliation_template,
)
from earnings_bench.schemas import Period


@click.group()
def main() -> None:
    """Earnings Call LLM Benchmark CLI."""


# -- W1 ------------------------------------------------------------------------

@main.command()
def universe() -> None:
    """Print the 50-company universe grouped by sector."""
    by_sector = get_by_sector()
    for sector, companies in sorted(by_sector.items()):
        click.echo(f"\n{sector} ({len(companies)})")
        for c in companies:
            click.echo(f"  {c.ticker:6s}  {c.name}")
    click.echo(f"\nTotal: {len(get_universe())} companies")


@main.command()
@click.option("--ticker", required=True)
@click.option("--year", type=int, required=True)
@click.option("--quarter", type=int, required=True)
def template(ticker: str, year: int, quarter: int) -> None:
    """Emit a blank Tier-A reconciliation CSV."""
    period = Period(fiscal_year=year, fiscal_quarter=quarter)
    path = make_reconciliation_template(ticker.upper(), period)
    click.echo(f"wrote {path}")


@main.command()
@click.argument("path", type=click.Path(exists=True, path_type=Path))
@click.option("--ticker", required=True)
@click.option("--year", type=int, required=True)
@click.option("--quarter", type=int, required=True)
@click.option("--call-date", type=click.DateTime(formats=["%Y-%m-%d"]), required=True)
def validate(path: Path, ticker: str, year: int, quarter: int, call_date) -> None:
    """Validate a filled reconciliation CSV through Pydantic."""
    period = Period(fiscal_year=year, fiscal_quarter=quarter)
    record = load_reconciliation(path, ticker.upper(), period, call_date.date())
    click.echo(
        f"OK — {record.ticker} {record.period}: "
        f"{len(record.headline_numbers)} headline, "
        f"{len(record.guidance)} guidance, "
        f"{len(record.segments)} segments, "
        f"{len(record.commentary)} commentary"
    )


# -- W2 ------------------------------------------------------------------------

@main.command()
@click.option("--ticker", required=True)
@click.option("--year", type=int, required=True)
@click.option("--quarter", type=int, required=True)
@click.option("--source", type=click.Choice(["alphavantage", "fmp"]), default="alphavantage",
              help="alphavantage: free key (~25/day). fmp: transcripts need a paid plan.")
@click.option("--to-snowflake/--no-snowflake", default=False, help="Upsert into RAW.TRANSCRIPTS")
def fetch(ticker: str, year: int, quarter: int, source: str, to_snowflake: bool) -> None:
    """Fetch one transcript (fiscal year + quarter) and cache it in data/transcripts/."""
    if source == "fmp":
        from earnings_bench.ingest.fmp import FMPClient as Client
    else:
        from earnings_bench.ingest.alpha_vantage import AlphaVantageClient as Client

    with Client() as client:
        t = client.fetch_transcript(ticker.upper(), year, quarter)
    if t is None:
        click.echo(f"{source} returned no transcript for {ticker} {year} Q{quarter}", err=True)
        raise SystemExit(1)
    click.echo(f"got {t.ticker} Q{t.fiscal_quarter} FY{t.fiscal_year} on {t.call_date} ({len(t.raw_text):,} chars)")

    from earnings_bench.ingest.local_store import save_transcript

    click.echo(f"cached to {save_transcript(t)}")

    if to_snowflake:
        from earnings_bench.ingest.snowflake_io import ensure_raw_tables, upsert_transcripts

        ensure_raw_tables()
        n = upsert_transcripts([t])
        click.echo(f"upserted {n} row(s) into RAW.TRANSCRIPTS")


@main.command("run-benchmark")
@click.option("--models", multiple=True, help="Model slugs; omit to run all 5")
@click.option("--strategies", multiple=True, help="Prompt strategies; omit to run all 3")
@click.option("--transcripts-dir", type=click.Path(path_type=Path), default=Path("data/transcripts"))
@click.option("--ground-truth-dir", type=click.Path(path_type=Path), default=Path("data/ground_truth"))
@click.option("--out", type=click.Path(path_type=Path), default=Path("data/benchmark_runs/latest.csv"))
def run_benchmark_cmd(models, strategies, transcripts_dir, ground_truth_dir, out) -> None:
    """Run the benchmark grid over cached transcripts that have Tier-A ground truth."""
    from earnings_bench.evals.runner import run_grid
    from earnings_bench.ingest.local_store import iter_transcripts, load_ground_truth
    from earnings_bench.models.registry import get_model

    transcripts = list(iter_transcripts(transcripts_dir))
    call_dates = {(t, fy, fq): d for t, fy, fq, _, d in transcripts}
    gt = load_ground_truth(call_dates, ground_truth_dir)
    if not gt:
        click.echo(f"No transcript in {transcripts_dir} has a matching Tier-A CSV in {ground_truth_dir}. "
                   "Run `earnings-bench fetch` and fill a `template` first.", err=True)
        raise SystemExit(1)
    specs = [get_model(m) for m in models] or None
    click.echo(f"Running {len(gt)} transcript(s) through the grid…")
    rows = run_grid(transcripts, gt, models=specs, strategies=list(strategies) or None, out_path=out)
    click.echo(f"wrote {len(rows)} row(s) to {out}")


@main.command("report")
@click.option("--runs", type=click.Path(path_type=Path),
              default=Path("data/benchmark_runs/latest.csv"))
@click.option("--out", type=click.Path(path_type=Path),
              default=Path("docs/benchmark_results.md"))
def report_cmd(runs: Path, out: Path) -> None:
    """Generate docs/benchmark_results.md from a benchmark-runs CSV."""
    from earnings_bench.evals.report import generate

    path = generate(runs, out)
    click.echo(f"wrote {path}")


# -- W3 ------------------------------------------------------------------------

def _read_csv(path: Path):
    import pandas as pd

    return pd.read_csv(path)


@main.command("train-price-direction")
@click.option("--features", type=click.Path(exists=True, path_type=Path), required=True,
              help="CSV from ml.features.compute_features (ticker, fiscal_year, fiscal_quarter, …)")
@click.option("--labels", type=click.Path(exists=True, path_type=Path), required=True,
              help="CSV from ingest.prices.build_price_labels")
@click.option("--model-name", default="xgboost", type=click.Choice(["xgboost", "logistic"]))
@click.option("--n-splits", type=int, default=5)
def train_price_direction_cmd(features: Path, labels: Path, model_name: str, n_splits: int) -> None:
    """Train the next-day price-direction classifier via walk-forward CV."""
    from earnings_bench.ml.price_direction import train_walk_forward

    rep = train_walk_forward(_read_csv(features), _read_csv(labels), model_name=model_name, n_splits=n_splits)
    click.echo(f"{rep.model}: mean AUC {rep.mean_auc:.3f}, mean F1 {rep.mean_f1:.3f} over {rep.folds} folds")


@main.command("train-hedge")
@click.option("--guidance", type=click.Path(exists=True, path_type=Path), required=True,
              help="CSV of guidance rows (Tier-A guidance records)")
@click.option("--actuals", type=click.Path(exists=True, path_type=Path), required=True,
              help="CSV with ticker, fiscal_year, fiscal_quarter, miss_magnitude")
@click.option("--n-splits", type=int, default=5)
def train_hedge_cmd(guidance: Path, actuals: Path, n_splits: int) -> None:
    """Train the guidance-hedge intensity ridge regressor."""
    from earnings_bench.ml.hedge_intensity import extract_features, train_hedge_regression

    rep = train_hedge_regression(extract_features(_read_csv(guidance)), _read_csv(actuals), n_splits=n_splits)
    click.echo(f"Ridge: mean R² {rep.mean_r2:.3f}, mean MAE {rep.mean_mae:.3f} over {rep.folds} folds")


@main.command("fit-topics")
@click.option("--transcripts-dir", type=click.Path(path_type=Path), default=Path("data/transcripts"))
@click.option("--out", type=click.Path(path_type=Path), default=Path("data/ml/topic_quarter_matrix.csv"))
def fit_topics_cmd(transcripts_dir: Path, out: Path) -> None:
    """Fit BERTopic over cached transcripts and write the sector × topic × quarter matrix."""
    import pandas as pd

    from earnings_bench.ingest.local_store import iter_transcripts
    from earnings_bench.ml.topic_drift import chunk_transcripts, fit_topics

    sectors = {c.ticker: c.sector for c in get_universe()}
    df = pd.DataFrame(
        [{"ticker": t, "fiscal_year": fy, "fiscal_quarter": fq, "raw_text": text, "sector": sectors.get(t, "Unknown")}
         for t, fy, fq, text, _ in iter_transcripts(transcripts_dir)]
    )
    if df.empty:
        click.echo(f"No transcripts in {transcripts_dir}", err=True)
        raise SystemExit(1)
    res = fit_topics(chunk_transcripts(df))
    out.parent.mkdir(parents=True, exist_ok=True)
    res.topic_quarter_matrix.to_csv(out)
    click.echo(f"{len(res.topic_labels)} topics; wrote {out}")


@main.command("drift-report")
@click.option("--reference", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--current", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--target-col", default=None)
def drift_report_cmd(reference: Path, current: Path, target_col: str | None) -> None:
    """Build an Evidently drift report comparing two feature snapshots."""
    from earnings_bench.ml.evidently_reports import quarterly_drift_report

    path = quarterly_drift_report(_read_csv(reference), _read_csv(current), target_col=target_col)
    click.echo(f"wrote {path}")


# -- W4 ------------------------------------------------------------------------

@main.command("run-agent")
@click.option("--question", required=True)
def run_agent_cmd(question: str) -> None:
    """Run the LangGraph agent against one question (requires the agent extras)."""
    from earnings_bench.agent.graph import build_graph
    from earnings_bench.agent.state import AgentState

    graph = build_graph()
    final = graph.invoke(AgentState(question=question))
    click.echo(final.get("final_answer", "(no answer)"))


@main.command("eval-agent")
@click.option("--questions", type=click.Path(path_type=Path),
              default=Path("data/agent_eval/questions.jsonl"))
@click.option("--out", type=click.Path(path_type=Path), default=Path("data/agent_eval/latest_report.csv"))
def eval_agent_cmd(questions: Path, out: Path) -> None:
    """Run the agent on every gold question, score it, and write a per-question CSV."""
    import csv
    import time

    from earnings_bench.agent.evals import AgentRunResult, aggregate_report, load_gold_questions, score_agent_run
    from earnings_bench.agent.graph import build_graph
    from earnings_bench.agent.state import AgentState

    gold = load_gold_questions(questions)
    graph = build_graph()
    scored = []
    for g in gold:
        t0 = time.perf_counter()
        final = graph.invoke(AgentState(question=g.question))
        result = AgentRunResult(
            question_id=g.id,
            answer=final.get("final_answer", ""),
            tools_called=[c["tool"] for c in final.get("tool_calls", [])],
            citations=list(final.get("citations", [])),
            trajectory_length=final.get("trajectory_length", 0),
            latency_ms=(time.perf_counter() - t0) * 1000,
            cost_usd=final.get("total_cost_usd", 0.0),
        )
        scored.append(score_agent_run(g, result))

    rep = aggregate_report(scored)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scored[0].keys()) if scored else ["question_id"])
        w.writeheader()
        w.writerows(scored)
    click.echo(
        f"n={rep.n}  success={rep.task_success_rate:.1%}  tools={rep.tool_selection_accuracy:.1%}  "
        f"citations={rep.citation_accuracy:.1%}  grounded={rep.groundedness_score:.1%}  → {out}"
    )


# -- W5 ------------------------------------------------------------------------

@main.command()
def dashboard() -> None:
    """Launch the Streamlit dashboard."""
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "streamlit", "run", "src/earnings_bench/dashboard/app.py"]
    subprocess.run(cmd, check=False)


if __name__ == "__main__":
    main()

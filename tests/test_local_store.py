from datetime import date

from click.testing import CliRunner

from earnings_bench.cli import main
from earnings_bench.ingest.fmp import FetchedTranscript
from earnings_bench.ingest.local_store import iter_transcripts, load_ground_truth, save_transcript


def test_transcript_roundtrip(tmp_path):
    t = FetchedTranscript("AAPL", 2024, 4, date(2024, 10, 31), "Revenue was $94.9 billion.")
    path = save_transcript(t, tmp_path)
    assert path.name == "AAPL_2024_Q4.json"
    assert list(iter_transcripts(tmp_path)) == [("AAPL", 2024, 4, "Revenue was $94.9 billion.", date(2024, 10, 31))]


def test_ground_truth_skips_unmatched(tmp_path):
    (tmp_path / "MSFT_2024_Q1.csv").write_text("record_type\n")
    assert load_ground_truth({("AAPL", 2024, 4): date(2024, 10, 31)}, tmp_path) == {}


def test_run_benchmark_without_data_exits(tmp_path):
    res = CliRunner().invoke(main, ["run-benchmark", "--transcripts-dir", str(tmp_path),
                                    "--ground-truth-dir", str(tmp_path)])
    assert res.exit_code == 1
    assert "No transcript" in res.output

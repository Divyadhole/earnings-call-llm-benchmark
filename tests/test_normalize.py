"""Tests for transcript normalization + deduplication."""

from __future__ import annotations

from earnings_bench.ingest.normalize import (
    content_hash,
    dedupe_batch,
    normalize_transcript,
)


def test_smart_quotes_folded() -> None:
    text = "Tim said “Revenue was $94.9 billion” and ‘grew 6%’."
    out, _ = normalize_transcript(text)
    assert "“" not in out and "”" not in out
    assert "‘" not in out and "’" not in out
    assert '"Revenue was $94.9 billion"' in out


def test_crlf_normalized_to_lf() -> None:
    text = "line one\r\nline two\r\n"
    out, _ = normalize_transcript(text)
    assert "\r" not in out
    assert out.count("\n") == 1


def test_boilerplate_stripped() -> None:
    text = "The following is a transcript of the AAPL call.\nTim Cook: Revenue was $94.9 billion."
    out, _ = normalize_transcript(text)
    assert "transcript of" not in out.lower()
    assert "Tim Cook" in out


def test_duplicate_lines_removed() -> None:
    long_line = "This is a long sentence that is clearly duplicated verbatim later in the transcript."
    text = f"{long_line}\nSomething else happens.\n{long_line}\nAnd then more."
    out, report = normalize_transcript(text)
    assert out.count(long_line) == 1
    assert report.duplicates_removed == 1


def test_short_duplicates_preserved() -> None:
    # "Thank you." repeated is legitimate — don't strip it
    text = "Thank you.\nAnalyst: Can you comment on China?\nTim Cook: Thank you."
    out, _ = normalize_transcript(text)
    assert out.count("Thank you.") == 2


def test_content_hash_stable_across_whitespace() -> None:
    a = "Revenue was $94.9 billion.\n\n\nServices grew 14%."
    b = "Revenue was $94.9 billion.\n\nServices grew 14%."
    assert content_hash(a) == content_hash(b)


def test_dedupe_batch_keeps_first_of_duplicates() -> None:
    a = ("t1", "Revenue was $94.9 billion.")
    b = ("t2", "Revenue was $94.9 billion.")  # exact dup
    c = ("t3", "Something totally different.")
    out = dedupe_batch([a, b, c])
    ids = [i for i, _ in out]
    assert ids == ["t1", "t3"]

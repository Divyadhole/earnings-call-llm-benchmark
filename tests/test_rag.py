"""Tests for RAG chunking and cosine search (no network, no model download)."""

from __future__ import annotations

import numpy as np

from earnings_bench.agent.rag import chunk_transcript, cosine_topk

SAMPLE_TRANSCRIPT = """\
Operator: Welcome to the Apple Q3 earnings call. I will now turn it over to Tim Cook.

Tim Cook: Thank you. Revenue for the quarter was $94.9 billion, up 6 percent year-over-year.
Services set a new all-time record of $25.0 billion, growing 14 percent year-over-year.
We saw strength across the board. iPhone revenue was $45 billion.

Luca Maestri: Thanks Tim. Gross margin was 46.3 percent for the quarter, near the high end of guidance.
Operating cash flow of $27 billion.

Operator: We will now begin the question-and-answer session.

Analyst: Can you comment on the China performance in the quarter?

Tim Cook: China revenue was approximately $15 billion. We saw improvement from the prior quarter.
"""


def test_chunk_detects_speakers() -> None:
    chunks = chunk_transcript(SAMPLE_TRANSCRIPT, target_tokens=200)
    speakers = {c.speaker for c in chunks if c.speaker}
    assert "Tim Cook" in speakers
    assert "Luca Maestri" in speakers


def test_chunk_tags_sections() -> None:
    chunks = chunk_transcript(SAMPLE_TRANSCRIPT, target_tokens=200)
    sections = {c.section for c in chunks}
    assert "prepared_remarks" in sections
    assert "q_and_a" in sections


def test_chunk_positions_monotonic() -> None:
    chunks = chunk_transcript(SAMPLE_TRANSCRIPT)
    positions = [c.position for c in chunks]
    assert positions == sorted(positions)


def test_chunk_splits_long_utterance() -> None:
    long_text = "Alice: " + " ".join(["foo"] * 1200)
    chunks = chunk_transcript(long_text, target_tokens=200, overlap_tokens=20)
    assert len(chunks) > 1
    assert all(c.speaker == "Alice" for c in chunks)


def test_cosine_topk_returns_sorted_by_similarity() -> None:
    rng = np.random.default_rng(0)
    index = rng.standard_normal(size=(20, 8)).astype(np.float32)
    index /= np.linalg.norm(index, axis=1, keepdims=True)
    query = index[5].copy()
    hits = cosine_topk(query, index, k=3)
    # The query matches its own row exactly, so index 5 should be top-1
    assert hits[0][0] == 5
    assert hits[0][1] > 0.99
    # Results are in descending order
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_cosine_topk_rejects_1d_index() -> None:
    import pytest

    with pytest.raises(ValueError):
        cosine_topk(np.zeros(4), np.zeros(4), k=1)

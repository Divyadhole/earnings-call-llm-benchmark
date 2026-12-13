"""Transcript normalization + deduplication.

Raw transcripts arrive with upstream artifacts: smart quotes, stray carriage
returns, boilerplate disclaimers, duplicated analyst Q turns when the same
question was asked twice, header/footer repetition from paginated sources.

This module standardizes the text so Tier-A, RAG chunking, and extraction
prompts all see the same input shape.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

# Smart quote / dash normalization
UNICODE_NORMALIZATIONS = {
    "‘": "'", "’": "'",
    "“": '"', "”": '"',
    "–": "-", "—": "-",
    "…": "...",
    " ": " ",
}

BOILERPLATE_PATTERNS = (
    r"the\s+following\s+is\s+a\s+(?:verbatim\s+)?transcript[^\n]*",
    r"copyright\s+\d{4}[^\n]*",
    r"all\s+rights\s+reserved[^\n]*",
    r"this\s+transcript\s+is\s+provided[^\n]*",
    r"participants?\s+of\s+the\s+call[^\n]*",
    r"edited\s+for\s+clarity[^\n]*",
)

OPERATOR_LEADIN = re.compile(
    r"^operator:?\s+(good\s+(?:morning|afternoon|evening)|welcome|thank\s+you)",
    re.IGNORECASE,
)


@dataclass
class NormalizationReport:
    original_chars: int
    normalized_chars: int
    chars_removed: int
    duplicates_removed: int
    sha256: str


def normalize_transcript(text: str) -> tuple[str, NormalizationReport]:
    """Normalize one raw transcript.

    Order:
        1. Unicode punctuation fold
        2. Normalize whitespace (CRLF -> LF, collapse runs)
        3. Strip page-header/footer boilerplate
        4. Dedupe repeated non-empty lines that appear within a short window
    """
    original_len = len(text)

    for src, dst in UNICODE_NORMALIZATIONS.items():
        text = text.replace(src, dst)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    for pat in BOILERPLATE_PATTERNS:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)

    text, dupes = _dedupe_repeated_lines(text)

    text = text.strip()
    normalized_len = len(text)
    return text, NormalizationReport(
        original_chars=original_len,
        normalized_chars=normalized_len,
        chars_removed=original_len - normalized_len,
        duplicates_removed=dupes,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def _dedupe_repeated_lines(text: str, window: int = 10, min_len: int = 30) -> tuple[str, int]:
    """Remove lines that duplicate another line within the last `window` lines.

    Only lines of length >= `min_len` are considered — short interjections like
    "Thank you." are legitimate repeats and left alone.
    """
    lines = text.split("\n")
    out: list[str] = []
    recent: list[str] = []
    removed = 0
    for ln in lines:
        stripped = ln.strip()
        if len(stripped) >= min_len and stripped in recent:
            removed += 1
            continue
        out.append(ln)
        if len(stripped) >= min_len:
            recent.append(stripped)
            if len(recent) > window:
                recent.pop(0)
    return "\n".join(out), removed


def content_hash(text: str) -> str:
    """Stable SHA-256 over normalized text — use as a dedup key."""
    normalized, _ = normalize_transcript(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def dedupe_batch(transcripts: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Dedupe a batch of (id, raw_text) pairs by normalized-content hash.
    Returns unique (id, raw_text) in input order (first wins on collision)."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for tid, text in transcripts:
        h = content_hash(text)
        if h in seen:
            continue
        seen.add(h)
        out.append((tid, text))
    return out

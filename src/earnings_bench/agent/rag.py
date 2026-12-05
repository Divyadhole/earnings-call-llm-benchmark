"""RAG — transcript chunking + embedding + cosine search.

Two moving parts:
    chunk_transcript(text)  — split a raw transcript into retrieval-sized chunks
    embed(texts)            — produce sentence-transformer embeddings (bge-small by default)
    cosine_topk(query, index) — simple in-memory vector search for dev/testing

In production the chunks + embeddings land in Snowflake's VECTOR column and
search runs via Snowflake Cortex Search. This module is the offline/testing
path and the source of truth for the chunking recipe.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None  # type: ignore[assignment]

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
TARGET_CHUNK_TOKENS = 300   # ~400-450 words of a call
CHUNK_OVERLAP_TOKENS = 50


@dataclass
class Chunk:
    text: str
    position: int
    speaker: str | None = None
    section: str | None = None   # "prepared_remarks" | "q_and_a"
    metadata: dict = field(default_factory=dict)


SPEAKER_RE = re.compile(r"^([A-Z][A-Za-z.\- ]{2,40}):\s", re.MULTILINE)
QNA_MARKERS = (
    r"question[- ]and[- ]answer",
    r"q&a session",
    r"questions and answers",
    r"we will now begin the question[- ]and[- ]answer",
)


def _split_into_blocks(text: str) -> list[tuple[str | None, str]]:
    """Split a transcript into (speaker, utterance) blocks.

    Falls back to one block when speaker labels aren't present.
    """
    text = text.strip()
    if not text:
        return []
    matches = list(SPEAKER_RE.finditer(text))
    if not matches:
        return [(None, text)]

    blocks: list[tuple[str | None, str]] = []
    for i, m in enumerate(matches):
        speaker = m.group(1).strip().rstrip(":")
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        utterance = text[start:end].strip()
        if utterance:
            blocks.append((speaker, utterance))
    return blocks


def _tag_section(blocks: list[tuple[str | None, str]]) -> list[tuple[str | None, str, str]]:
    """Mark each block as prepared_remarks vs q_and_a."""
    section = "prepared_remarks"
    out: list[tuple[str | None, str, str]] = []
    for speaker, utt in blocks:
        lowered = utt.lower()
        if section == "prepared_remarks" and any(re.search(p, lowered) for p in QNA_MARKERS):
            section = "q_and_a"
        out.append((speaker, utt, section))
    return out


def chunk_transcript(
    text: str,
    target_tokens: int = TARGET_CHUNK_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[Chunk]:
    """Split a raw transcript into speaker-aware, section-tagged chunks.

    Chunks aim for ~target_tokens word-tokens with ~overlap_tokens overlap
    for retrieval recall. Each chunk is tagged with the speaker (when
    detectable) and the section ("prepared_remarks" or "q_and_a").
    """
    blocks = _tag_section(_split_into_blocks(text))
    chunks: list[Chunk] = []
    position = 0

    for speaker, utt, section in blocks:
        words = utt.split()
        if len(words) <= target_tokens:
            chunks.append(Chunk(text=utt, position=position, speaker=speaker, section=section))
            position += 1
            continue
        start = 0
        while start < len(words):
            end = min(start + target_tokens, len(words))
            chunk_words = words[start:end]
            chunks.append(
                Chunk(
                    text=" ".join(chunk_words),
                    position=position,
                    speaker=speaker,
                    section=section,
                )
            )
            position += 1
            if end == len(words):
                break
            start = end - overlap_tokens
    return chunks


def embed(texts: list[str], model_name: str = DEFAULT_EMBEDDING_MODEL) -> np.ndarray:
    """Embed a list of chunk texts. Returns an (N, D) float32 matrix."""
    if SentenceTransformer is None:
        raise ImportError("Install the `agent` extras: sentence-transformers")
    model = SentenceTransformer(model_name)
    vecs = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return np.asarray(vecs, dtype=np.float32)


def cosine_topk(
    query_vec: np.ndarray,
    index_vecs: np.ndarray,
    k: int = 5,
) -> list[tuple[int, float]]:
    """Return the k most similar chunk indices (by cosine sim)."""
    if index_vecs.ndim != 2:
        raise ValueError("index_vecs must be 2-D (N, D)")
    scores = index_vecs @ query_vec
    idx = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in idx]

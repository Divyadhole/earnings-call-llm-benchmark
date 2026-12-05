"""Standalone verifier — LLM-as-judge that checks numeric claims against facts.

Used by the verify_node in graph.py and also by the standalone groundedness
metric in agent/evals.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUMERIC_CLAIM_RE = re.compile(
    r"""
    (?P<prefix>[A-Za-z][A-Za-z\s]*?)\s*       # the metric name-ish prefix
    (?P<sign>[+\-]?)\s*
    (?P<value>\$?\s*[\d]+(?:,\d{3})*(?:\.\d+)?)
    \s*(?P<unit>%|bps|basis\s*points|billion|million|thousand|B|M|K)?
    """,
    re.VERBOSE | re.IGNORECASE,
)


@dataclass
class ExtractedClaim:
    raw: str
    prefix: str
    value_text: str
    unit: str | None


def extract_numeric_claims(text: str) -> list[ExtractedClaim]:
    """Pull numeric claims out of a draft answer. Each match is one claim
    that the verifier must support with evidence."""
    out: list[ExtractedClaim] = []
    for m in NUMERIC_CLAIM_RE.finditer(text):
        out.append(
            ExtractedClaim(
                raw=m.group(0).strip(),
                prefix=m.group("prefix").strip(),
                value_text=m.group("value").strip(),
                unit=(m.group("unit") or "").strip() or None,
            )
        )
    return out


def claim_is_supported(claim: ExtractedClaim, evidence_texts: list[str]) -> bool:
    """Lightweight pre-check: the claim's value appears verbatim in at least
    one evidence passage. The full LLM judge runs on failures."""
    needle = claim.value_text.replace(" ", "").replace("$", "")
    for ev in evidence_texts:
        haystack = ev.replace(" ", "").replace("$", "")
        if needle in haystack:
            return True
    return False

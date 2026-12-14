"""Score an ExtractionResult against Tier-A ground truth.

Matching is by *content*, not wording: a predicted row matches a ground-truth
row of the same type when its numbers agree (after unit scaling) and its
metric / segment names share a meaningful token. Each ground-truth row can be
matched once (greedy one-to-one).

Only record types present in the ground truth are scored, so a ground-truth
file without commentary rows doesn't penalise models for extracting commentary.

Metrics:
  - accuracy (recall):   fraction of ground-truth rows the model recovered
  - hallucination_rate:  fraction of scored predicted rows containing a number
                         that does not appear in the transcript near a word of
                         the row's metric or segment name (fabricated).
                         Without transcript text, falls back to unmatched_rate.
  - unmatched_rate:      fraction of scored predicted rows with no ground-truth
                         match (includes true-but-unlabelled facts)
  - cost_per_correct:    USD per correctly extracted row
  - 95% bootstrap CIs (1000 resamples) for accuracy and hallucination rate
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from earnings_bench.schemas import (
    ExtractionRecord,
    GuidanceRange,
    HeadlineNumber,
    ManagementCommentary,
    SegmentResult,
)

Fact = HeadlineNumber | GuidanceRange | SegmentResult | ManagementCommentary

_UNIT_SCALE = {"absolute": 1, "thousands": 10**3, "millions": 10**6, "billions": 10**9}
_SYNONYMS = {
    "sales": "revenue", "revenues": "revenue", "net_revenue": "revenue", "earnings_per_share": "eps",
    "profit_per_share": "eps",
    "comparable": "comp", "comps": "comp", "margin_pct": "margin", "percentage": "pct", "percent": "pct",
    "capital_expenditures": "capex", "nii": "net_interest_income",
}
_STOP_TOKENS = {"total", "the", "of", "and", "q", "quarter", "full", "year", "fy", "pct", "growth", "usd", "cc",
                "adjusted", "diluted", "gaap", "non", "reported", "company", "segment"}


def _kind(f: Fact) -> str:
    return {HeadlineNumber: "headline", GuidanceRange: "guidance",
            SegmentResult: "segment", ManagementCommentary: "commentary"}[type(f)]


def _tokens(*names: str | None) -> set[str]:
    text = "_".join(n for n in names if n).lower().replace("&", "_").replace("-", "_").replace(" ", "_")
    for k, v in _SYNONYMS.items():
        text = text.replace(k, v)
    return {t for t in re.split(r"[^a-z0-9]+", text) if t and t not in _STOP_TOKENS}


def _scaled(v: Decimal | None, unit: str | None) -> Decimal | None:
    if v is None:
        return None
    return v * _UNIT_SCALE.get(str(getattr(unit, "value", unit) or "absolute"), 1)


def _close(a: Decimal | None, b: Decimal | None, rel: float = 0.005) -> bool:
    if a is None or b is None:
        return False
    if a == b:
        return True
    return abs(a - b) <= abs(b) * Decimal(str(rel))


def _close_any_scale(a: Decimal | None, b: Decimal | None) -> bool:
    """For unit-less fields (segment values): 44600000000 matches 44.6 (billions)."""
    if a is None or b is None:
        return False
    return any(_close(a, b * Decimal(m)) or _close(a * Decimal(m), b) for m in (1, 10**3, 10**6, 10**9))


def _unit_name(u) -> str:
    return str(getattr(u, "value", u) or "absolute")


def _same_unit_or_close(gv: Decimal | None, pv: Decimal | None, gu, pu) -> bool:
    """Equal after unit scaling. A bare-number match also counts, but only when the
    model gave no unit ('absolute', its default): models often drop the unit, but a
    prediction that *states* a different unit (94 millions vs 94 billions) is wrong."""
    if _close(_scaled(pv, pu), _scaled(gv, gu)):
        return True
    return _unit_name(pu) == "absolute" and _close(pv, gv)


def _matches(gt: Fact, pred: Fact) -> bool:
    if _kind(gt) != _kind(pred):
        return False
    if isinstance(gt, HeadlineNumber):
        assert isinstance(pred, HeadlineNumber)
        return (_same_unit_or_close(gt.value, pred.value, gt.unit, pred.unit)
                and bool(_tokens(gt.metric) & _tokens(pred.metric) or not _tokens(gt.metric)))
    if isinstance(gt, GuidanceRange):
        assert isinstance(pred, GuidanceRange)
        want = [v for v in (gt.low, gt.high, gt.point) if v is not None]
        have = [v for v in (pred.low, pred.high, pred.point) if v is not None]
        nums_ok = bool(want) and all(any(_same_unit_or_close(w, h, gt.unit, pred.unit) for h in have) for w in want)
        return nums_ok and bool(_tokens(gt.metric) & _tokens(pred.metric) or not _tokens(gt.metric))
    if isinstance(gt, SegmentResult):
        assert isinstance(pred, SegmentResult)
        if not _tokens(gt.segment_name) & _tokens(pred.segment_name):
            return False
        value_ok = gt.value is None or pred.value is None or _close_any_scale(pred.value, gt.value)
        yoy_ok = (gt.yoy_change_pct is None or pred.yoy_change_pct is None
                  or _close(pred.yoy_change_pct, gt.yoy_change_pct))
        # need at least one number to agree, and none to contradict
        agrees = (gt.value is not None and _close_any_scale(pred.value, gt.value)) or (
            gt.yoy_change_pct is not None and _close(pred.yoy_change_pct, gt.yoy_change_pct))
        return agrees and value_ok and yoy_ok
    assert isinstance(gt, ManagementCommentary) and isinstance(pred, ManagementCommentary)
    return bool(_tokens(gt.topic) & _tokens(pred.topic)) and gt.sentiment == pred.sentiment


def _facts(record: ExtractionRecord) -> list[Fact]:
    return [*record.headline_numbers, *record.guidance, *record.segments, *record.commentary]


def _numbers(f: Fact) -> list[Decimal]:
    if isinstance(f, HeadlineNumber):
        return [f.value]
    if isinstance(f, GuidanceRange):
        return [v for v in (f.low, f.high, f.point) if v is not None]
    if isinstance(f, SegmentResult):
        return [v for v in (f.value, f.yoy_change_pct) if v is not None]
    return []


CONTEXT_CHARS = 400  # how close a number must sit to its metric's words to count as grounded


def _positions(v: Decimal, flat: str) -> list[int]:
    """Where the number appears in comma-free text (with or without trailing zeros)."""
    s = f"{abs(v).normalize():f}"
    variants = {s}
    if "." in s:  # 94.0 said as "94"
        variants.add(s.rstrip("0").rstrip("."))
    return [m.start() for x in variants
            for m in re.finditer(rf"(?<![\d.]){re.escape(x)}(?![\d]|\.\d)", flat)]


def _in_text(v: Decimal, text: str) -> bool:
    """Does the number appear anywhere in the text (with or without thousands separators)?"""
    return bool(_positions(v, text.replace(",", "")))


def _label_tokens(f: Fact) -> set[str]:
    if isinstance(f, SegmentResult):
        return _tokens(f.segment_name) | _tokens(f.metric)
    return _tokens(getattr(f, "metric", None) or getattr(f, "topic", None))


def is_fabricated(f: Fact, transcript_text: str) -> bool:
    """A number counts as grounded if it, or the same amount in another unit
    (94000000000 vs "94 billion"), appears in the transcript within CONTEXT_CHARS
    of a word from the row's metric or segment name. Requiring that context stops
    small invented numbers (a 2% here, a 15 there) passing just because the same
    digits occur somewhere in an hour-long call."""
    flat = transcript_text.replace(",", "")
    labels = _label_tokens(f)

    def near_label(pos: int) -> bool:
        if not labels:
            return True
        window = flat[max(0, pos - CONTEXT_CHARS): pos + CONTEXT_CHARS]
        return bool(labels & _tokens(window))

    def grounded(v: Decimal) -> bool:
        cands = [v] + [v / Decimal(d) for d in (10**3, 10**6, 10**9) if abs(v) >= d]
        return any(near_label(p) for c in cands for p in _positions(c, flat))

    return any(not grounded(v) for v in _numbers(f))


@dataclass
class ScoringResult:
    n_ground_truth: int
    n_predicted: int
    n_correct: int
    accuracy: float
    hallucination_rate: float
    cost_per_correct: float
    accuracy_ci: tuple[float, float]
    hallucination_ci: tuple[float, float]
    unmatched_rate: float = 0.0


def score_extraction(
    prediction: ExtractionRecord | None,
    ground_truth: ExtractionRecord,
    total_cost_usd: float,
    bootstrap_n: int = 1000,
    seed: int = 42,
    transcript_text: str | None = None,
) -> ScoringResult:
    """Score one prediction against one ground-truth extraction."""
    gt = _facts(ground_truth)
    kinds = {_kind(f) for f in gt}
    pred = [f for f in _facts(prediction) if _kind(f) in kinds] if prediction is not None else []

    unused = list(range(len(gt)))
    recovered = [False] * len(gt)
    pred_matched = [False] * len(pred)
    for pi, p in enumerate(pred):
        for gi in unused:
            if _matches(gt[gi], p):
                recovered[gi] = pred_matched[pi] = True
                unused.remove(gi)
                break

    n_gt, n_pred, n_correct = len(gt), len(pred), sum(recovered)
    unmatched = [not m for m in pred_matched]
    fabricated = [is_fabricated(p, transcript_text) for p in pred] if transcript_text is not None else unmatched

    return ScoringResult(
        n_ground_truth=n_gt,
        n_predicted=n_pred,
        n_correct=n_correct,
        accuracy=n_correct / n_gt if n_gt else 0.0,
        hallucination_rate=sum(fabricated) / n_pred if n_pred else 0.0,
        cost_per_correct=total_cost_usd / n_correct if n_correct else float("inf"),
        accuracy_ci=_bootstrap_rate(recovered, bootstrap_n, seed),
        hallucination_ci=_bootstrap_rate(fabricated, bootstrap_n, seed) if pred else (0.0, 0.0),
        unmatched_rate=sum(unmatched) / n_pred if n_pred else 0.0,
    )


def _bootstrap_rate(observations: list[bool], n: int, seed: int) -> tuple[float, float]:
    """95% bootstrap CI for the mean of a 0/1 series."""
    if not observations:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    arr = np.asarray(observations, dtype=float)
    samples = rng.choice(arr, size=(n, len(arr)), replace=True)
    rates = samples.mean(axis=1)
    return (float(np.quantile(rates, 0.025)), float(np.quantile(rates, 0.975)))

"""Multi-signal confidence model."""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.global_align import GlobalShift
from src.local_align import AlignResult
from src.triage import TriageResult, area_ratio, recorded_total_sqm


@dataclass
class ConfidenceSignals:
    peak_corr: float
    edge_score: float
    edge_improvement: float
    area_consistency: float
    global_agreement: float
    placement_prior: float


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def global_agreement(local_dx: float, local_dy: float, global_shift: GlobalShift) -> float:
    dev = math.hypot(local_dx - global_shift.dx_m, local_dy - global_shift.dy_m)
    # 0m deviation -> 1.0; 30m+ -> ~0
    return _clamp(1.0 - dev / 35.0)


def area_consistency_score(corrected_area_sqm: float, row) -> float:
    total = recorded_total_sqm(row)
    if total is None or total <= 0:
        return 0.5
    ratio = corrected_area_sqm / total
    return _clamp(1.0 - abs(math.log(ratio)))


def compute_signals(
    align: AlignResult,
    triage: TriageResult,
    row,
    global_shift: GlobalShift,
    corrected_area_sqm: float,
) -> ConfidenceSignals:
    placement = triage.placement_score if triage.placement_score is not None else 0.3
    return ConfidenceSignals(
        peak_corr=_clamp(align.peak_corr),
        edge_score=_clamp(align.edge_score),
        edge_improvement=_clamp(align.edge_improvement * 5.0),
        area_consistency=area_consistency_score(corrected_area_sqm, row),
        global_agreement=global_agreement(align.total_dx_m, align.total_dy_m, global_shift),
        placement_prior=_clamp(1.0 - placement),
    )


def confidence_from_signals(signals: ConfidenceSignals) -> float:
    """Weighted blend tuned for calibration, not max IoU on public truths."""
    w = {
        "peak_corr": 0.22,
        "edge_score": 0.18,
        "edge_improvement": 0.28,
        "area_consistency": 0.12,
        "global_agreement": 0.12,
        "placement_prior": 0.08,
    }
    raw = (
        w["peak_corr"] * signals.peak_corr
        + w["edge_score"] * signals.edge_score
        + w["edge_improvement"] * signals.edge_improvement
        + w["area_consistency"] * signals.area_consistency
        + w["global_agreement"] * signals.global_agreement
        + w["placement_prior"] * signals.placement_prior
    )
    conf = _clamp(raw)
    # Require multiple strong signals for high confidence
    strong = sum(
        1
        for v in (signals.peak_corr, signals.edge_score, signals.global_agreement)
        if v >= 0.45
    )
    if conf > 0.7 and strong < 2:
        conf = 0.68
    if signals.peak_corr < 0.2:
        conf = min(conf, 0.45)
    return round(conf, 3)

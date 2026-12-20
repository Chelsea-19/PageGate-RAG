"""Calibration-only router hyperparameter selection and Leave-One-Domain-Out (LODO) calibration."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
import math

from pagegate.evaluator import evaluate_ranking
from pagegate.router import MarginMode, RoutingConfig, compute_stage1_margin
from pagegate.schema import QuerySnapshot


def _percentile(values: Sequence[float], p: float) -> float:
    s = sorted(values)
    pos = (p / 100.0) * (len(s) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(s[lo] if lo == hi else s[lo] + (pos - lo) * (s[hi] - s[lo]))


def calibrate_on_split(
    cal_snapshots: Sequence[QuerySnapshot],
    stage2_scores_by_qid: Mapping[str, Sequence[float] | None],
    *,
    limit: int = 8,
    k: int = 10,
    target_rerank_cap: float = 0.45,
    weight_grid: Sequence[float] = (0.40, 0.50, 0.55, 0.60, 0.70),
    percentile_grid: Sequence[int] = (20, 25, 30, 35, 40, 45),
    rerank_penalty: float = 0.015,
    margin_mode: MarginMode = "raw",
) -> dict[str, Any]:
    """Select frozen (margin_threshold, stage1_weight) strictly on the calibration split."""
    margins: list[float] = []
    for snap in cal_snapshots:
        pref = snap.frozen_prefix(limit)
        if len(pref) >= 2:
            m = compute_stage1_margin(pref, mode=margin_mode)
            if m is not None and math.isfinite(m):
                margins.append(float(m))
    if not margins:
        raise ValueError("Calibration split has no multi-candidate queries")

    tau_candidates = sorted({round(_percentile(margins, p), 4) for p in percentile_grid})
    s2_map = dict(stage2_scores_by_qid)
    best: dict[str, Any] | None = None
    grid_rows: list[dict[str, Any]] = []

    for w1 in weight_grid:
        for tau in tau_candidates:
            rep = evaluate_ranking(
                cal_snapshots,
                s2_map,
                config=RoutingConfig(
                    margin_threshold=tau,
                    margin_mode=margin_mode,
                    fusion_mode="zscore_linear",
                    stage1_weight=float(w1),
                    top_k_return=limit,
                ),
                limit=limit,
                k=k,
            )
            ndcg10 = float(rep["strict"]["ndcg"] or 0.0)
            rr = float(rep["rerank_rate"])
            # Penalize rerank compute gently; enforce rerank cap strictly when feasible.
            utility = ndcg10 - rerank_penalty * rr
            row = {
                "margin_threshold": tau,
                "stage1_weight": float(w1),
                "cal_ndcg10": round(ndcg10, 4),
                "cal_rerank_rate": round(rr, 4),
                "utility": round(utility, 5),
                "within_cap": rr <= target_rerank_cap + 1e-9,
            }
            grid_rows.append(row)
            if row["within_cap"]:
                if best is None or (row["utility"], row["cal_ndcg10"], -row["cal_rerank_rate"]) > (
                    best["utility"],
                    best["cal_ndcg10"],
                    -best["cal_rerank_rate"],
                ):
                    best = row

    if best is None:
        best = max(grid_rows, key=lambda r: (r["utility"], r["cal_ndcg10"]))

    return {
        "selected_margin_threshold": best["margin_threshold"],
        "selected_stage1_weight": best["stage1_weight"],
        "margin_mode": margin_mode,
        "calibration_ndcg10": best["cal_ndcg10"],
        "calibration_rerank_rate": best["cal_rerank_rate"],
        "target_rerank_cap": target_rerank_cap,
        "rerank_penalty": rerank_penalty,
        "n_calibration_queries": len(cal_snapshots),
        "grid_size": len(grid_rows),
    }


def calibrate_leave_one_domain_out(
    all_snapshots: Sequence[QuerySnapshot],
    stage2_scores_by_qid: Mapping[str, Sequence[float] | None],
    *,
    limit: int = 8,
    k: int = 10,
    target_rerank_cap: float = 0.45,
    margin_mode: MarginMode = "raw",
) -> dict[str, dict[str, Any]]:
    """For each domain d, fit (tau, w1) strictly on all other domains and return frozen parameters for d."""
    domains = sorted({s.domain for s in all_snapshots})
    out: dict[str, dict[str, Any]] = {}
    for held_dom in domains:
        train_snaps = [s for s in all_snapshots if s.domain != held_dom]
        out[held_dom] = calibrate_on_split(
            train_snaps,
            stage2_scores_by_qid,
            limit=limit,
            k=k,
            target_rerank_cap=target_rerank_cap,
            margin_mode=margin_mode,
        )
    return out

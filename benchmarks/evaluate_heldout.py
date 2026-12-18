"""Held-out multi-K evaluation across all 6 baselines (including matched-budget random routing) and LODO."""

from __future__ import annotations

from collections import defaultdict
import math
import random
from typing import Any, Mapping, Sequence

from pagegate.evaluator import _query_metrics
from pagegate.router import MarginGatedRouter, RoutingConfig, fuse_zscore_linear
from pagegate.schema import PageKey, QuerySnapshot, normalize_page_key

from .bootstrap_analysis import paired_doc_clustered_bootstrap
from .calibrate_router import calibrate_leave_one_domain_out


def _pct(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return round(float(s[idx]), 2)


def evaluate_policy_multik(
    snapshots: Sequence[QuerySnapshot],
    stage2_scores_by_qid: Mapping[str, Sequence[float] | None],
    *,
    name: str,
    config: RoutingConfig,
    limit: int = 8,
    stage1_latency_by_qid: Mapping[str, float] | None = None,
    stage2_latency_by_qid: Mapping[str, float] | None = None,
    highlight: bool = False,
) -> dict[str, Any]:
    """Evaluate one policy across K in {1, 5, 10} with per-domain, macro, micro, and failure telemetry."""
    router = MarginGatedRouter(config)
    per_query: list[dict[str, Any]] = []
    rerank_count = 0
    invalid_count = 0
    failure_count = 0
    cand_recalls: list[float] = []
    replayed_lats: list[float] = []

    for snap in snapshots:
        if not snap.gold_pages:
            continue
        prefix = snap.frozen_prefix(limit)
        cand_keys = {c.key for c in prefix}
        cand_hit = len(snap.gold_pages & cand_keys) / len(snap.gold_pages)
        cand_recalls.append(cand_hit)

        s2_vals = stage2_scores_by_qid.get(snap.qid)

        def _s2_fn(_q: str, _keys: Sequence[PageKey], vals=s2_vals) -> Sequence[float]:
            if vals is None:
                raise MemoryError("stage2_oom_or_missing")
            return vals

        decision = router.route(snap.query, prefix, stage2_score_fn=_s2_fn)
        if decision.rerank_triggered:
            rerank_count += 1
        if decision.status != "ok":
            failure_count += 1
            if decision.reason == "invalid_stage2_scores":
                invalid_count += 1

        s1_ms = float((stage1_latency_by_qid or {}).get(snap.qid, 0.0))
        s2_ms = float((stage2_latency_by_qid or {}).get(snap.qid, 0.0)) if decision.rerank_triggered else 0.0
        replayed_lats.append(s1_ms + s2_ms)

        if decision.status == "ok":
            ranked = [normalize_page_key(r["doc_id"], r["page_id"]) for r in decision.ranked_pages]
            m1 = _query_metrics(snap.gold_pages, ranked, 1)
            m5 = _query_metrics(snap.gold_pages, ranked, 5)
            m10 = _query_metrics(snap.gold_pages, ranked, 10)
        else:
            zero = {"ndcg": 0.0, "recall": 0.0, "rr": 0.0, "hits": 0.0}
            m1 = m5 = m10 = zero

        per_query.append(
            {
                "qid": snap.qid,
                "domain": snap.domain,
                "doc_id": next(iter(snap.gold_pages)).doc_id,
                "status": decision.status,
                "route": decision.route,
                "stage1_margin": decision.stage1_margin,
                "rerank_triggered": decision.rerank_triggered,
                "candidate_recall": round(cand_hit, 4),
                "strict_ndcg1": round(m1["ndcg"], 4),
                "strict_ndcg5": round(m5["ndcg"], 4),
                "strict_ndcg10": round(m10["ndcg"], 4),
                "recall1": round(m1["recall"], 4),
                "recall5": round(m5["recall"], 4),
                "recall10": round(m10["recall"], 4),
                "mrr10": round(m10["rr"], 4),
                "replayed_latency_ms": round(s1_ms + s2_ms, 2),
            }
        )

    n = len(per_query)
    if n == 0:
        raise ValueError("No labelled queries in held-out evaluation")

    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_query:
        by_dom[row["domain"]].append(row)

    per_domain: dict[str, dict[str, Any]] = {}
    for dom, rows in sorted(by_dom.items()):
        m = len(rows)
        per_domain[dom] = {
            "n": m,
            "strict_ndcg1": round(sum(r["strict_ndcg1"] for r in rows) / m, 4),
            "strict_ndcg5": round(sum(r["strict_ndcg5"] for r in rows) / m, 4),
            "strict_ndcg10": round(sum(r["strict_ndcg10"] for r in rows) / m, 4),
            "recall10": round(sum(r["recall10"] for r in rows) / m, 4),
            "mrr10": round(sum(r["mrr10"] for r in rows) / m, 4),
            "rerank_rate": round(sum(int(r["rerank_triggered"]) for r in rows) / m, 4),
        }

    macro_ndcg10 = round(sum(d["strict_ndcg10"] for d in per_domain.values()) / len(per_domain), 4)
    macro_mrr10 = round(sum(d["mrr10"] for d in per_domain.values()) / len(per_domain), 4)

    return {
        "name": name,
        "highlight": highlight,
        "margin_threshold": config.margin_threshold,
        "fusion_mode": config.fusion_mode,
        "stage1_weight": config.stage1_weight,
        "n_queries": n,
        "candidate_recall": round(sum(cand_recalls) / n, 4),
        "rerank_rate": round(rerank_count / n, 4),
        "rerank_queries": rerank_count,
        "invalid_output_rate": round(invalid_count / n, 4),
        "failure_rate": round(failure_count / n, 4),
        "strict_ndcg1": round(sum(r["strict_ndcg1"] for r in per_query) / n, 4),
        "strict_ndcg5": round(sum(r["strict_ndcg5"] for r in per_query) / n, 4),
        "strict_ndcg10": round(sum(r["strict_ndcg10"] for r in per_query) / n, 4),
        "macro_ndcg10": macro_ndcg10,
        "recall1": round(sum(r["recall1"] for r in per_query) / n, 4),
        "recall5": round(sum(r["recall5"] for r in per_query) / n, 4),
        "recall10": round(sum(r["recall10"] for r in per_query) / n, 4),
        "mrr10": round(sum(r["mrr10"] for r in per_query) / n, 4),
        "macro_mrr10": macro_mrr10,
        "replayed_latency_mean_ms": round(sum(replayed_lats) / n, 2),
        "replayed_latency_p50_ms": _pct(replayed_lats, 0.50),
        "replayed_latency_p95_ms": _pct(replayed_lats, 0.95),
        "replayed_latency_p99_ms": _pct(replayed_lats, 0.99),
        "latency_measurement_tag": "REPLAYED",
        "per_domain": per_domain,
        "per_query": per_query,
    }


def evaluate_random_routing_matched_budget(
    snapshots: Sequence[QuerySnapshot],
    stage2_scores_by_qid: Mapping[str, Sequence[float] | None],
    *,
    target_rerank_rate: float,
    stage1_weight: float,
    limit: int = 8,
    n_trials: int = 200,
    seed: int = 2026,
    stage1_latency_by_qid: Mapping[str, float] | None = None,
    stage2_latency_by_qid: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact expected metrics & paired per-query expectation for random routing at matched rerank rate."""
    labelled = [s for s in snapshots if s.gold_pages]
    n = len(labelled)
    p = max(0.0, min(1.0, float(target_rerank_rate)))
    n_pick = round(p * n)

    # Precompute Stage-1 only vs Fused Z-score metrics for every query.
    s1_rows: list[dict[str, float]] = []
    fz_rows: list[dict[str, float]] = []
    for snap in labelled:
        pref = snap.frozen_prefix(limit)
        s1_ranked = [c.key for c in pref]
        s1_m1 = _query_metrics(snap.gold_pages, s1_ranked, 1)
        s1_m5 = _query_metrics(snap.gold_pages, s1_ranked, 5)
        s1_m10 = _query_metrics(snap.gold_pages, s1_ranked, 10)
        s1_ms = float((stage1_latency_by_qid or {}).get(snap.qid, 0.0))
        s1_rows.append(
            {
                "ndcg1": s1_m1["ndcg"],
                "ndcg5": s1_m5["ndcg"],
                "ndcg10": s1_m10["ndcg"],
                "rec1": s1_m1["recall"],
                "rec5": s1_m5["recall"],
                "rec10": s1_m10["recall"],
                "mrr10": s1_m10["rr"],
                "lat": s1_ms,
            }
        )

        s2_vals = stage2_scores_by_qid.get(snap.qid)
        if s2_vals is not None:
            fused = fuse_zscore_linear([c.stage1_score for c in pref], s2_vals, stage1_weight=stage1_weight)
            order = sorted(range(len(pref)), key=lambda i: -fused[i])
            fz_ranked = [pref[i].key for i in order]
            fz_m1 = _query_metrics(snap.gold_pages, fz_ranked, 1)
            fz_m5 = _query_metrics(snap.gold_pages, fz_ranked, 5)
            fz_m10 = _query_metrics(snap.gold_pages, fz_ranked, 10)
            s2_ms = float((stage2_latency_by_qid or {}).get(snap.qid, 0.0))
            fz_rows.append(
                {
                    "ndcg1": fz_m1["ndcg"],
                    "ndcg5": fz_m5["ndcg"],
                    "ndcg10": fz_m10["ndcg"],
                    "rec1": fz_m1["recall"],
                    "rec5": fz_m5["recall"],
                    "rec10": fz_m10["recall"],
                    "mrr10": fz_m10["rr"],
                    "lat": s1_ms + s2_ms,
                }
            )
        else:
            fz_rows.append({k: 0.0 for k in ("ndcg1", "ndcg5", "ndcg10", "rec1", "rec5", "rec10", "mrr10")} | {"lat": s1_ms})

    rng = random.Random(seed)
    trial_ndcg10: list[float] = []
    q_ndcg10_acc = [0.0] * n
    q_ndcg5_acc = [0.0] * n
    q_ndcg1_acc = [0.0] * n
    q_rec1_acc = [0.0] * n
    q_rec5_acc = [0.0] * n
    q_rec10_acc = [0.0] * n
    q_mrr_acc = [0.0] * n
    q_lat_acc = [0.0] * n

    idx_all = list(range(n))
    for _ in range(n_trials):
        chosen = set(rng.sample(idx_all, n_pick)) if n_pick > 0 else set()
        t_sum = 0.0
        for i in range(n):
            r = fz_rows[i] if i in chosen else s1_rows[i]
            t_sum += r["ndcg10"]
            q_ndcg1_acc[i] += r["ndcg1"]
            q_ndcg5_acc[i] += r["ndcg5"]
            q_ndcg10_acc[i] += r["ndcg10"]
            q_rec1_acc[i] += r["rec1"]
            q_rec5_acc[i] += r["rec5"]
            q_rec10_acc[i] += r["rec10"]
            q_mrr_acc[i] += r["mrr10"]
            q_lat_acc[i] += r["lat"]
        trial_ndcg10.append(t_sum / n)

    per_query = []
    for i, snap in enumerate(labelled):
        per_query.append(
            {
                "qid": snap.qid,
                "domain": snap.domain,
                "doc_id": next(iter(snap.gold_pages)).doc_id,
                "strict_ndcg1": round(q_ndcg1_acc[i] / n_trials, 4),
                "strict_ndcg5": round(q_ndcg5_acc[i] / n_trials, 4),
                "strict_ndcg10": round(q_ndcg10_acc[i] / n_trials, 4),
                "recall1": round(q_rec1_acc[i] / n_trials, 4),
                "recall5": round(q_rec5_acc[i] / n_trials, 4),
                "recall10": round(q_rec10_acc[i] / n_trials, 4),
                "mrr10": round(q_mrr_acc[i] / n_trials, 4),
                "replayed_latency_ms": round(q_lat_acc[i] / n_trials, 2),
            }
        )

    trial_ndcg10.sort()
    return {
        "name": f"Random Routing Matched Budget ({n_pick}/{n} = {n_pick/n*100:.1f}%)",
        "highlight": False,
        "margin_threshold": None,
        "fusion_mode": "zscore_linear",
        "stage1_weight": stage1_weight,
        "n_queries": n,
        "n_trials": n_trials,
        "rerank_rate": round(n_pick / n, 4),
        "rerank_queries": n_pick,
        "strict_ndcg1": round(sum(r["strict_ndcg1"] for r in per_query) / n, 4),
        "strict_ndcg5": round(sum(r["strict_ndcg5"] for r in per_query) / n, 4),
        "strict_ndcg10": round(sum(trial_ndcg10) / n_trials, 4),
        "trial_ndcg10_p05": round(trial_ndcg10[int(0.05 * n_trials)], 4),
        "trial_ndcg10_p95": round(trial_ndcg10[min(n_trials - 1, int(0.95 * n_trials))], 4),
        "recall1": round(sum(r["recall1"] for r in per_query) / n, 4),
        "recall5": round(sum(r["recall5"] for r in per_query) / n, 4),
        "recall10": round(sum(r["recall10"] for r in per_query) / n, 4),
        "mrr10": round(sum(r["mrr10"] for r in per_query) / n, 4),
        "replayed_latency_mean_ms": round(sum(r["replayed_latency_ms"] for r in per_query) / n, 2),
        "latency_measurement_tag": "REPLAYED",
        "per_query": per_query,
    }


def evaluate_heldout_suite(
    heldout_snapshots: Sequence[QuerySnapshot],
    all_snapshots_for_lodo: Sequence[QuerySnapshot],
    stage2_scores_by_qid: Mapping[str, Sequence[float] | None],
    *,
    frozen_tau: float,
    frozen_w1: float,
    limit: int = 8,
    stage1_latency_by_qid: Mapping[str, float] | None = None,
    stage2_latency_by_qid: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Run all 6 held-out baselines + doc-clustered 95% CIs + Leave-One-Domain-Out evaluation."""
    p_s1 = evaluate_policy_multik(
        heldout_snapshots, stage2_scores_by_qid,
        name="ColQwen2 Only (0% Rerank)",
        config=RoutingConfig(margin_threshold=0.0, fusion_mode="zscore_linear", stage1_weight=frozen_w1, top_k_return=limit),
        limit=limit, stage1_latency_by_qid=stage1_latency_by_qid, stage2_latency_by_qid=stage2_latency_by_qid,
    )
    p_naive = evaluate_policy_multik(
        heldout_snapshots, stage2_scores_by_qid,
        name="Naive Full Rerank Override (100%)",
        config=RoutingConfig(margin_threshold=999.0, fusion_mode="override", stage1_weight=0.0, top_k_return=limit),
        limit=limit, stage1_latency_by_qid=stage1_latency_by_qid, stage2_latency_by_qid=stage2_latency_by_qid,
    )
    p_rrf = evaluate_policy_multik(
        heldout_snapshots, stage2_scores_by_qid,
        name="Full RRF Fusion (100%)",
        config=RoutingConfig(margin_threshold=999.0, fusion_mode="rrf", stage1_weight=frozen_w1, top_k_return=limit),
        limit=limit, stage1_latency_by_qid=stage1_latency_by_qid, stage2_latency_by_qid=stage2_latency_by_qid,
    )
    p_full_z = evaluate_policy_multik(
        heldout_snapshots, stage2_scores_by_qid,
        name="Full Z-Score Fusion (100%)",
        config=RoutingConfig(margin_threshold=999.0, fusion_mode="zscore_linear", stage1_weight=frozen_w1, top_k_return=limit),
        limit=limit, stage1_latency_by_qid=stage1_latency_by_qid, stage2_latency_by_qid=stage2_latency_by_qid,
    )
    p_gated = evaluate_policy_multik(
        heldout_snapshots, stage2_scores_by_qid,
        name=f"PageGate Margin-Gated Z-Score (frozen tau={frozen_tau}, w1={frozen_w1})",
        config=RoutingConfig(margin_threshold=frozen_tau, fusion_mode="zscore_linear", stage1_weight=frozen_w1, top_k_return=limit),
        limit=limit, stage1_latency_by_qid=stage1_latency_by_qid, stage2_latency_by_qid=stage2_latency_by_qid,
        highlight=True,
    )
    p_rand = evaluate_random_routing_matched_budget(
        heldout_snapshots, stage2_scores_by_qid,
        target_rerank_rate=p_gated["rerank_rate"],
        stage1_weight=frozen_w1,
        limit=limit,
        stage1_latency_by_qid=stage1_latency_by_qid,
        stage2_latency_by_qid=stage2_latency_by_qid,
    )

    paired = {
        "gated_vs_stage1": paired_doc_clustered_bootstrap(p_s1["per_query"], p_gated["per_query"]),
        "gated_vs_naive_override": paired_doc_clustered_bootstrap(p_naive["per_query"], p_gated["per_query"]),
        "gated_vs_full_zscore": paired_doc_clustered_bootstrap(p_full_z["per_query"], p_gated["per_query"]),
        "gated_vs_random_matched_budget": paired_doc_clustered_bootstrap(p_rand["per_query"], p_gated["per_query"]),
        "full_zscore_vs_naive_override": paired_doc_clustered_bootstrap(p_naive["per_query"], p_full_z["per_query"]),
    }

    # Leave-One-Domain-Out cross-domain transfer
    lodo_cals = calibrate_leave_one_domain_out(all_snapshots_for_lodo, stage2_scores_by_qid, limit=limit)
    lodo_results: dict[str, Any] = {}
    for dom, cal in lodo_cals.items():
        dom_snaps = [s for s in all_snapshots_for_lodo if s.domain == dom]
        d_s1 = evaluate_policy_multik(
            dom_snaps, stage2_scores_by_qid, name="s1",
            config=RoutingConfig(margin_threshold=0.0, fusion_mode="zscore_linear", stage1_weight=cal["selected_stage1_weight"], top_k_return=limit),
            limit=limit,
        )
        d_naive = evaluate_policy_multik(
            dom_snaps, stage2_scores_by_qid, name="naive",
            config=RoutingConfig(margin_threshold=999.0, fusion_mode="override", stage1_weight=0.0, top_k_return=limit),
            limit=limit,
        )
        d_gated = evaluate_policy_multik(
            dom_snaps, stage2_scores_by_qid, name="lodo_gated",
            config=RoutingConfig(margin_threshold=cal["selected_margin_threshold"], fusion_mode="zscore_linear", stage1_weight=cal["selected_stage1_weight"], top_k_return=limit),
            limit=limit,
        )
        d_fullz = evaluate_policy_multik(
            dom_snaps, stage2_scores_by_qid, name="fullz",
            config=RoutingConfig(margin_threshold=999.0, fusion_mode="zscore_linear", stage1_weight=cal["selected_stage1_weight"], top_k_return=limit),
            limit=limit,
        )
        lodo_results[dom] = {
            "n_queries": len(dom_snaps),
            "calibrated_on_other_domains_tau": cal["selected_margin_threshold"],
            "calibrated_on_other_domains_w1": cal["selected_stage1_weight"],
            "stage1_ndcg10": d_s1["strict_ndcg10"],
            "naive_override_ndcg10": d_naive["strict_ndcg10"],
            "lodo_gated_ndcg10": d_gated["strict_ndcg10"],
            "full_zscore_ndcg10": d_fullz["strict_ndcg10"],
            "lodo_rerank_rate": d_gated["rerank_rate"],
            "delta_vs_stage1": round(d_gated["strict_ndcg10"] - d_s1["strict_ndcg10"], 4),
        }

    return {
        "policies": [p_s1, p_naive, p_rrf, p_full_z, p_gated, p_rand],
        "paired_comparisons": paired,
        "leave_one_domain_out": lodo_results,
    }

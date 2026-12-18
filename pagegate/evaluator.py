"""Multi-K retrieval/reranking evaluation, domain degradation audit, doc-clustered CIs, and Pareto sweeps."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import random
from typing import Any, Sequence

from .router import MarginGatedRouter, RoutingConfig
from .schema import PageKey, QuerySnapshot, normalize_page_key


def _query_metrics(gold: frozenset[PageKey], ranked: Sequence[PageKey], k: int) -> dict[str, float]:
    positions = [i for i, p in enumerate(ranked[:k], start=1) if p in gold]
    dcg = sum(1.0 / math.log2(i + 1) for i in positions)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
    return {
        "ndcg": dcg / ideal if ideal else 0.0,
        "recall": len(positions) / len(gold) if gold else 0.0,
        "rr": 1.0 / positions[0] if positions else 0.0,
        "hits": float(len(positions)),
    }


def evaluate_ranking(
    snapshots: Sequence[QuerySnapshot],
    stage2_scores_by_qid: dict[str, Sequence[float] | None],
    *,
    config: RoutingConfig,
    limit: int = 15,
    k: int = 10,
    stage1_latency_ms: float = 45.0,
    stage2_latency_by_qid: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate one routing/fusion policy against frozen Stage-1 snapshots with strict & fallback metrics."""
    router = MarginGatedRouter(config)
    labelled = [s for s in snapshots if s.gold_pages]
    strict_rows: list[tuple[dict[str, float], int]] = []
    fallback_rows: list[tuple[dict[str, float], int]] = []
    per_query: list[dict[str, Any]] = []
    statuses: Counter[str] = Counter()
    rerank_count = 0
    latencies: list[float] = []

    for snap in labelled:
        prefix = snap.frozen_prefix(limit)
        base_ranked = [c.key for c in prefix]
        base_m = _query_metrics(snap.gold_pages, base_ranked, k)
        s2_vals = stage2_scores_by_qid.get(snap.qid)

        def _s2_fn(_q: str, _keys: Sequence[PageKey], vals=s2_vals) -> Sequence[float]:
            if vals is None:
                raise MemoryError("oom_or_missing_stage2")
            return vals

        decision = router.route(snap.query, prefix, stage2_score_fn=_s2_fn)
        statuses[decision.status] += 1
        if decision.rerank_triggered:
            rerank_count += 1
        s2_ms = (stage2_latency_by_qid or {}).get(snap.qid, 0.0) if decision.rerank_triggered else 0.0
        latencies.append(stage1_latency_ms + s2_ms)

        if decision.status == "ok":
            ranked = [normalize_page_key(r["doc_id"], r["page_id"]) for r in decision.ranked_pages]
            m = _query_metrics(snap.gold_pages, ranked, k)
            strict_rows.append((m, len(snap.gold_pages)))
            fallback_rows.append((m, len(snap.gold_pages)))
        else:
            zero_m = {"ndcg": 0.0, "recall": 0.0, "rr": 0.0, "hits": 0.0}
            strict_rows.append((zero_m, len(snap.gold_pages)))
            fallback_rows.append((base_m, len(snap.gold_pages)))
            m = zero_m

        per_query.append(
            {
                "qid": snap.qid,
                "domain": snap.domain,
                "doc_id": next(iter(snap.gold_pages)).doc_id,
                "status": decision.status,
                "route": decision.route,
                "rerank_triggered": decision.rerank_triggered,
                "strict_ndcg": round(m["ndcg"], 4),
                "stage1_ndcg": round(base_m["ndcg"], 4),
                "ndcg_delta": round(m["ndcg"] - base_m["ndcg"], 4),
            }
        )

    def _agg(rows: list[tuple[dict[str, float], int]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0, "ndcg": None, "macro_recall": None, "micro_recall": None, "mrr": None}
        n = len(rows)
        return {
            "n": n,
            "ndcg": round(sum(r[0]["ndcg"] for r in rows) / n, 4),
            "macro_recall": round(sum(r[0]["recall"] for r in rows) / n, 4),
            "micro_recall": round(sum(r[0]["hits"] for r in rows) / sum(r[1] for r in rows), 4),
            "mrr": round(sum(r[0]["rr"] for r in rows) / n, 4),
        }

    lat_sorted = sorted(latencies)
    p50 = round(lat_sorted[len(lat_sorted) // 2], 1) if lat_sorted else None
    p95 = round(lat_sorted[min(len(lat_sorted) - 1, math.ceil(0.95 * len(lat_sorted)) - 1)], 1) if lat_sorted else None
    mean_lat = round(sum(latencies) / len(latencies), 1) if latencies else None

    return {
        "k": k,
        "limit": limit,
        "rerank_rate": round(rerank_count / len(labelled), 4) if labelled else 0.0,
        "rerank_queries": rerank_count,
        "n_labelled": len(labelled),
        "statuses": dict(statuses),
        "strict": _agg(strict_rows),
        "fallback_to_retrieval": _agg(fallback_rows),
        "latency_mean_ms": mean_lat,
        "latency_p50_ms": p50,
        "latency_p95_ms": p95,
        "per_query": per_query,
    }


def summarize_by_domain(eval_report: dict[str, Any]) -> dict[str, Any]:
    """Stratify strict nDCG and Stage-1 baseline by domain to expose per-domain degradation."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eval_report["per_query"]:
        buckets[row["domain"]].append(row)
    out: dict[str, Any] = {}
    degraded: list[str] = []
    for dom, items in sorted(buckets.items()):
        s1 = sum(x["stage1_ndcg"] for x in items) / len(items)
        s2 = sum(x["strict_ndcg"] for x in items) / len(items)
        if s2 + 1e-9 < s1:
            degraded.append(dom)
        out[dom] = {
            "n": len(items),
            "stage1_ndcg": round(s1, 4),
            "policy_ndcg": round(s2, 4),
            "delta": round(s2 - s1, 4),
            "rerank_rate": round(sum(x["rerank_triggered"] for x in items) / len(items), 4),
        }
    return {"domains": out, "degraded_domains": degraded}


def document_clustered_bootstrap(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Document-clustered paired 95% bootstrap CI for strict nDCG delta (B - A)."""
    map_a = {r["qid"]: r for r in report_a["per_query"]}
    map_b = {r["qid"]: r for r in report_b["per_query"]}
    if map_a.keys() != map_b.keys() or not map_a:
        raise ValueError("Paired bootstrap requires identical query IDs")
    clusters: dict[str, list[float]] = defaultdict(list)
    diffs: list[float] = []
    for qid in sorted(map_a):
        d = float(map_b[qid]["strict_ndcg"] - map_a[qid]["strict_ndcg"])
        clusters[map_a[qid]["doc_id"]].append(d)
        diffs.append(d)
    cl_list = list(clusters.values())
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        draw = [cl_list[rng.randrange(len(cl_list))] for _ in range(len(cl_list))]
        flat = [v for g in draw for v in g]
        boots.append(sum(flat) / len(flat))
    boots.sort()
    return {
        "n_queries": len(diffs),
        "n_documents": len(cl_list),
        "mean_delta_b_minus_a": round(sum(diffs) / len(diffs), 4),
        "ci_low": round(boots[int(0.025 * len(boots))], 4),
        "ci_high": round(boots[int(0.975 * len(boots))], 4),
        "improved": sum(1 for d in diffs if d > 1e-9),
        "regressed": sum(1 for d in diffs if d < -1e-9),
    }


def evaluate_policies_pareto(
    snapshots: Sequence[QuerySnapshot],
    stage2_scores_by_qid: dict[str, Sequence[float] | None],
    *,
    margin_grid: Sequence[float],
    limit: int = 15,
    k: int = 10,
    stage1_weight: float = 0.55,
    stage1_latency_ms: float = 45.0,
    stage2_latency_by_qid: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Sweep margin thresholds to build the nDCG@K vs Rerank-Rate / Latency Pareto curve."""
    points = []
    for tau in margin_grid:
        rep = evaluate_ranking(
            snapshots,
            stage2_scores_by_qid,
            config=RoutingConfig(
                margin_threshold=float(tau),
                fusion_mode="zscore_linear",
                stage1_weight=stage1_weight,
                top_k_return=limit,
            ),
            limit=limit,
            k=k,
            stage1_latency_ms=stage1_latency_ms,
            stage2_latency_by_qid=stage2_latency_by_qid,
        )
        points.append(
            {
                "margin_threshold": float(tau),
                "rerank_rate": rep["rerank_rate"],
                "strict_ndcg": rep["strict"]["ndcg"],
                "mrr": rep["strict"]["mrr"],
                "macro_recall": rep["strict"]["macro_recall"],
                "latency_mean_ms": rep["latency_mean_ms"],
                "latency_p95_ms": rep["latency_p95_ms"],
            }
        )
    return points

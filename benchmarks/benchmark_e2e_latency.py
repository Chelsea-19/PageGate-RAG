"""True online uncached end-to-end latency harness for PageGate-RAG (Stage-2 skipped when margin >= tau)."""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

from pagegate.router import MarginGatedRouter, RoutingConfig
from pagegate.schema import PageCandidate, PageKey


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return round(float(s[idx]), 2)


def run_online_e2e_benchmark(
    queries: Sequence[dict[str, Any]],
    *,
    stage1_retrieve_fn: Callable[[str], Sequence[PageCandidate]],
    stage2_rerank_fn: Callable[[str, Sequence[PageKey]], Sequence[float]],
    config: RoutingConfig,
    policy_name: str,
    sync_fn: Callable[[], None] | None = None,
    warmup_queries: int = 2,
    gpu_hourly_usd: float = 0.70,
) -> dict[str, Any]:
    """Execute genuine online routing end-to-end; Stage-2 is NEVER invoked when margin >= tau."""
    router = MarginGatedRouter(config)
    sync = sync_fn or (lambda: None)

    cold_start_ms: float | None = None
    for idx in range(min(warmup_queries, len(queries))):
        sync()
        t0 = time.perf_counter()
        cands = list(stage1_retrieve_fn(queries[idx]["query"]))
        router.route(queries[idx]["query"], cands, stage2_score_fn=stage2_rerank_fn)
        sync()
        dt = (time.perf_counter() - t0) * 1000.0
        if idx == 0:
            cold_start_ms = round(dt, 2)

    rows: list[dict[str, Any]] = []
    stage2_actual_calls = 0
    wall_start = time.perf_counter()

    for q in queries:
        sync()
        t_total_0 = time.perf_counter()
        cands = list(stage1_retrieve_fn(q["query"]))
        sync()
        t_s1 = (time.perf_counter() - t_total_0) * 1000.0

        called_s2 = False
        t_s2 = 0.0

        def _timed_s2(query_text: str, keys: Sequence[PageKey]) -> Sequence[float]:
            nonlocal called_s2, t_s2, stage2_actual_calls
            called_s2 = True
            stage2_actual_calls += 1
            sync()
            ts = time.perf_counter()
            out = stage2_rerank_fn(query_text, keys)
            sync()
            t_s2 = (time.perf_counter() - ts) * 1000.0
            return out

        decision = router.route(q["query"], cands, stage2_score_fn=_timed_s2)
        sync()
        t_total = (time.perf_counter() - t_total_0) * 1000.0
        t_overhead = max(0.0, t_total - t_s1 - t_s2)

        rows.append(
            {
                "policy": policy_name,
                "qid": q["qid"],
                "domain": q["domain"],
                "rerank_executed": called_s2,
                "status": decision.status,
                "stage1_ms": round(t_s1, 2),
                "stage2_ms": round(t_s2, 2),
                "routing_fusion_overhead_ms": round(t_overhead, 2),
                "total_e2e_ms": round(t_total, 2),
            }
        )

    wall_s = time.perf_counter() - wall_start
    totals = [r["total_e2e_ms"] for r in rows]
    mean_ms = sum(totals) / len(totals) if totals else 0.0
    qps = len(rows) / wall_s if wall_s > 0 else 0.0
    # Cost per 1,000 queries derived from measured GPU wall time & reference on-demand L4 hourly rate (ESTIMATED).
    cost_per_1k_usd = ((mean_ms / 1000.0) * 1000.0 / 3600.0) * gpu_hourly_usd

    return {
        "policy": policy_name,
        "measurement_tag": "MEASURED",
        "cost_measurement_tag": "ESTIMATED",
        "n_queries": len(rows),
        "warmup_queries": min(warmup_queries, len(queries)),
        "cold_start_ms": cold_start_ms,
        "stage2_actual_calls": stage2_actual_calls,
        "actual_rerank_rate": round(stage2_actual_calls / len(rows), 4) if rows else 0.0,
        "mean_e2e_ms": round(mean_ms, 2),
        "p50_e2e_ms": _percentile(totals, 0.50),
        "p95_e2e_ms": _percentile(totals, 0.95),
        "p99_e2e_ms": _percentile(totals, 0.99),
        "tail_latency_note": (
            "P95/P99 are measured on n=" + str(len(rows)) + "; treat P99 as directional at small sample size."
            if len(rows) < 200
            else "Measured on >=200 queries."
        ),
        "throughput_qps": round(qps, 3),
        "est_cost_per_1k_queries_usd": round(cost_per_1k_usd, 4),
        "gpu_hourly_reference_usd": gpu_hourly_usd,
        "rows": rows,
    }

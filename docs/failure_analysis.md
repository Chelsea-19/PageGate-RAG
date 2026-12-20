# PageGate-RAG Failure Analysis & Diagnostic Audit

All findings below trace directly to `results/v2/benchmark_summary.json` and `results/v2/per_query_results.csv` (`n=211` document-disjoint held-out queries across `174` documents, zero overlap with the historical `n=80` pilot).

## 1. Why Held-Out Gains Are Narrower Than the Exploratory Pilot
- **Historical Pilot (`n=80`, `results/pareto_benchmark.json`)**: Used an in-sample 35th-percentile threshold (`tau=1.789`) on 80 queries and reconstructed latency via component-timing replay (`REPLAYED`).
- **Hardened Held-Out v2 (`n=211`, `results/v2/benchmark_summary.json`)**: Froze `(tau=0.375, w1=0.40)` strictly on the separate 109-query calibration split (`93` documents). On the untouched `n=211` held-out test set:
  - `ColQwen2 Only (0% Rerank)`: `0.8218` Strict nDCG@10 (Candidate Recall@8 = `92.89%`)
  - `Full Z-Score Fusion (100%)`: `0.8264` (`+0.0046` ceiling over Stage-1)
  - `PageGate Margin-Gated (38.9% rerank)`: `0.8239` (`+0.0021` vs Stage-1, 95% CI `[-0.0072, +0.0116]`; `-0.0025` vs Full Z-Score, 95% CI `[-0.0114, +0.0064]`)
  - **Key Takeaway**: Because Stage-1 `ColQwen2` already captures most recoverable relevance within top-8 candidates, every paired quality CI spans zero (`excludes_zero=false`). The primary statistically decisive win of margin gating is **measured online latency & GPU throughput** (`-68.7%` mean E2E latency, `3.19x` throughput, `13.0x` faster P50), NOT claiming statistically significant quality superiority over 100% fusion.

## 2. Concrete Failure Modes Observed in v2

### Failure Mode A — Stage-1 Candidate Recall Ceiling (Unrecoverable by Any Reranker)
- Across the `n=211` held-out queries, top-8 candidate recall is `92.89%` (`196/211`; 15 queries do not contain the gold page inside the Stage-1 top-8 slate). No Stage-2 reranker or fusion rule can recover a missing page; fixing this requires Stage-1 index expansion or higher `rerank_limit` at higher Stage-2 cost.

### Failure Mode B — `docvqa` Stage-2 Degradation (Even Under Fusion)
- In Leave-One-Domain-Out (`n=80` queries in `docvqa`), `ColQwen2` alone achieved `0.7066` Strict nDCG@10, whereas `Naive 100% Override` dropped to `0.6974` (`-0.92 pp`) and `Full Z-Score / LODO Gated` reached `0.7004` (`-0.62 pp`).
- Root cause: Scanned forms and multi-field receipts often contain visually similar template headers where `Qwen3-VL-Reranker-2B` assigns high scores to near-duplicate form pages, slightly overriding `ColQwen2`'s fine-grained patch MaxSim match.

### Failure Mode C — Cross-Domain Margin Scale Shift (Exposed by LODO)
- Leave-One-Domain-Out revealed strong margin scale heterogeneity across domains when applying a global scalar threshold `tau`:
  - `arxivqa` (`cal_tau=0.1875`): reranked only `3.8%` (`+0.0064` nDCG@10)
  - `infovqa` (`cal_tau=0.125`): reranked only `2.5%` (`+0.0063` nDCG@10)
  - `tabfquad` (`cal_tau=0.55`): reranked `98.8%` (`+0.0118` nDCG@10) because dense French financial tables compress `ColQwen2`'s top-1/top-2 gap.
- Mitigation implemented in `pagegate/router.py` and audited in `results/v2/normalized_margin_lodo.json`: `QuantileMarginNormalizer` (`PageGate-Q`, unlabeled tie-broken ECDF) compresses LODO trigger-rate drift from `98.2 pp` to `1.9 pp` (`0.8300` Strict nDCG@10 at `19.9%` rerank), and `RollingQuantileNormalizer` (`PageGate-RQ`, causal `W=25`) compresses drift to `17.3 pp` without target-domain batching.

### Failure Mode D — Bimodal Tail Latency (P95/P99)
- In true online E2E execution (`n=60` held-out queries), `PageGate` reduced P50 latency `13.0x` (`3132.2 ms -> 241.2 ms`) and mean latency `68.7%` (`2923.9 ms -> 915.7 ms`), **but P95 (`3303.8 ms`) and P99 (`3610.3 ms`) remain anchored to the Stage-2 rerank path** whenever `actual_rerank_rate > 5%`. Any strict tail-latency SLA must pair margin gating with a Stage-2 timeout / smaller `rerank_limit`.

# PageGate-RAG Benchmark Protocol

## 1. Research Question
Can an adaptive margin-gated reranking policy preserve visual document retrieval quality while reducing multimodal cross-encoder inference cost on unseen documents and unseen domains?

## 2. Historical Pilot vs. Hardened Held-Out Benchmark (v2)

| Dimension | Historical Pilot (`results/pareto_benchmark.json`) | Hardened Held-Out v2 (`results/v2/benchmark_summary.json`) |
| :--- | :--- | :--- |
| Corpus & Queries | 240 pages / 80 queries (first 20/domain) | Document-disjoint fresh pool (`skip_pilot_prefix=60`), 4 ViDoRe domains |
| Threshold Selection | **In-sample** 35th percentile (`tau=1.789`) on the same 80 queries | **Calibration split only** (~35% documents); frozen `(tau, w1)` evaluated untouched on held-out test (~65% documents) |
| Leakage Controls | None (single exploratory set) | Verified 0 shared `doc_id`, 0 shared `(doc_id, page_id)`, 0 shared normalized queries; SHA-256 recorded in `split_manifest.json` |
| Cross-Domain Generalization | Domain stratification only | **Leave-One-Domain-Out (LODO)**: calibrate on 3 domains, evaluate untouched on the 4th |
| Random Baseline | Not included | **Matched-Budget Random Routing** (200-trial expectation at exact same rerank count) |
| Uncertainty Quantification | Point estimates only | **Document-clustered paired bootstrap 95% CIs** (`n_boot=2000`) |
| Latency Measurement | **Component-timing replay (`REPLAYED`)**: `median(S1) + S2[qid]` | **True Online Uncached End-to-End (`MEASURED`)** with both models resident on GPU + `torch.cuda.synchronize()`, genuinely skipping Stage-2 when `margin >= tau` |

## 3. Research Integrity Tags
Every metric in `results/` and `README.md` carries an explicit provenance tag:
- `MEASURED`: Observed directly during live GPU inference with CUDA synchronization.
- `REPLAYED`: Reconstructed from cached per-stage GPU timings on frozen candidate pools.
- `ESTIMATED`: Derived cost figure (e.g., $/1,000 queries from measured wall time × reference L4 on-demand hourly rate `$0.70/hr`).
- `SYNTHETIC` / `NOT_RUN` / `FAILED` / `PARTIAL`: Explicitly flagged whenever applicable.

## 4. Reproducibility
- All Hugging Face dataset and model revisions are resolved and pinned to exact commit SHAs inside `benchmark_summary.json` and `split_manifest.json`.
- Hardware (`GPU`, `VRAM`, `dtype`), warmup count, `rerank_limit`, and `cuda_sync` method are recorded verbatim.

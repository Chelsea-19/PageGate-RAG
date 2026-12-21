# PageGate-RAG

[Adaptive retrieval API and CPU HTTP measurements](docs/API.md) · [Install v0.3.0](https://github.com/Chelsea-19/PageGate-RAG/releases/download/v0.3.0/pagegate_rag-0.3.0-py3-none-any.whl)

**Margin-gated hybrid visual document RAG router** that selectively invokes a multimodal cross-encoder (`Qwen3-VL-Reranker-2B`) only when Stage-1 late-interaction retrieval (`ColQwen2`) has a narrow top-1/top-2 score margin—cutting **measured online end-to-end latency by 68.7%** (`2923.9 ms -> 915.7 ms`, **3.19x throughput**) on an NVIDIA L4 while preserving **99.7%** of full-fusion retrieval quality on a document-disjoint held-out benchmark.

[Live Pareto Explorer](https://chelsea-19.github.io/PageGate-RAG/) · [Held-Out Benchmark Notebook](./notebooks/run_vidore_heldout_eval.ipynb) · [Benchmark Protocol](./docs/benchmark_protocol.md) · [![CI](https://github.com/Chelsea-19/PageGate-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Chelsea-19/PageGate-RAG/actions/workflows/ci.yml)

---

## Offline quick check

[Run in Google Colab](https://colab.research.google.com/github/Chelsea-19/PageGate-RAG/blob/main/examples/quickstart.ipynb) · [Report a reproduction](https://github.com/Chelsea-19/PageGate-RAG/issues/new?template=reproduction.md)

Replay a margin gate with cached page scores and count actual second-stage requests. Run from the repository root with Python 3.11.

```sh
python -m pip install .
pagegate-replay examples/input.jsonl
```

Set threshold to 0 to skip the cached scorer. Replay latency excludes model inference.

[Input example](examples/input.jsonl) · [Releases](https://github.com/Chelsea-19/PageGate-RAG/releases) · [Contribute](CONTRIBUTING.md)

Import `check` from `pagegate.batch` and pass a dictionary matching the example. The command reads JSON Lines from a path or stdin. Empty input or malformed records exit 1. Inspect each result for domain failures. The wheel covers offline checks. The demo assets stay in the source repository.

## Why this problem matters

Visual document RAG replaces brittle OCR chunking with page-image retrievers such as **ColQwen2** (`~241 ms` online E2E on NVIDIA L4). Adding a heavy multimodal cross-encoder (**Qwen3-VL-Reranker-2B**, `~2.9 s` per top-8 slate) unconditionally to every query increases mean latency by `12x` and can degrade domains where Stage-1 patch matching is already strong (e.g., `docvqa` under naive score override). Production systems need an auditable routing gate and rigorous, leakage-free evaluation separating **real online latency** from cached score replay.

## Key contributions

- **Margin-Gated Adaptive Routing (`MarginGatedRouter`)**: Computes top-1 minus top-2 Stage-1 margin (`m = s1 - s2`) or candidate-slate dispersion-normalized margins (`slate_std`, `slate_iqr`) and skips Stage-2 inference completely when `m >= tau`, with explicit `min_stage1_confidence` refusal and typed OOM/timeout/missing-page error handling.
- **BF16 Tie-Broken Quantile Gating (`PageGate-Q` / `PageGate-RQ`)**: Provides unlabeled empirical quantile normalization (`QuantileMarginNormalizer`) with deterministic SHA-256 tie-breaking for `bfloat16`-quantized zero-margin ties, plus a strictly causal sliding-window variant (`RollingQuantileNormalizer`, `W=25`).
- **Scale-Invariant Hybrid Fusion**: Replaces destructive naive reranker override with Z-score linear fusion (`w1 * z(s1) + (1 - w1) * z(s2)`) and weighted RRF over cross-document `PageKey(doc_id, page_id)` identifiers.
- **Leakage-Free Held-Out & LODO Evaluation Suite (`benchmarks/`)**: Enforces zero document, page, and normalized-query overlap between calibration and held-out test (`split_manifest.json` with SHA-256), includes a 200-trial matched-budget random routing baseline, Leave-One-Domain-Out (LODO) transfer, and document-clustered paired bootstrap 95% CIs.
- **True Dual-Resident Online End-to-End Timing (`MEASURED`)**: Keeps both `ColQwen2` and `Qwen3-VL-Reranker-2B` loaded in BF16 (`10.18 GB` peak allocated VRAM on L4) with `torch.cuda.synchronize()`, genuinely bypassing Stage-2 on high-margin queries.

## System architecture

![PageGate-RAG System Architecture](./docs/assets/architecture.svg)

---

## Results

![PageGate-RAG v2 Held-Out Quality & Online E2E Latency](./docs/assets/heldout_results.svg)

### 1. Hardened Held-Out Benchmark v2 (`results/v2/benchmark_summary.json` — `MEASURED` / `REPLAYED`)

- **Corpus & Zero-Leakage Split**: `320` unique page images / `320` fresh queries across 4 public ViDoRe domains (`docvqa`, `infovqa`, `tabfquad`, `arxivqa`), excluding the first 60 rows/domain (all historical pilot docs/queries). Split strictly by document into **`109` calibration queries (`93` docs)** and **`211` held-out test queries (`174` docs)** (`shared_docs = 0`, `shared_pages = 0`, `shared_queries = 0`).
- **Frozen Calibration Parameters** (selected strictly on `n=109` calibration): `tau = 0.375`, `stage1_weight = 0.40` (`rerank_limit = 8`, Candidate Recall@8 = `92.89%`).
- **Hardware & Pinned Revisions**: NVIDIA L4 (`22.0 GB`, `bfloat16`), `vidore/colqwen2-v1.0@2b6ac8fb37f4` (isolated peak `5,877.0 MB`), `Qwen/Qwen3-VL-Reranker-2B@4bd860ac4f15` (isolated peak `6,151.0 MB`; dual-resident peak `10,427.1 MB`).

| Policy (Held-Out `n=211`, `174` docs) | Rerank Rate | Strict nDCG@1 | Strict nDCG@5 | Strict nDCG@10 | Macro nDCG@10 | Recall@10 | MRR@10 | Replayed Mean Latency (`REPLAYED`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ColQwen2 Only (`0%`) | 0.0% | 0.6919 | 0.8169 | 0.8218 | 0.8236 | 0.9289 | 0.7859 | 238.8 ms |
| Naive Full Rerank Override (`100%`) | 100.0% | 0.7014 | 0.8216 | 0.8250 | 0.8266 | 0.9289 | 0.7902 | 2974.0 ms |
| Full RRF Fusion (`100%`) | 100.0% | **0.7062** | **0.8256** | **0.8286** | **0.8304** | 0.9289 | **0.7950** | 2974.0 ms |
| Full Z-Score Fusion (`100%`) | 100.0% | 0.7014 | 0.8231 | 0.8264 | 0.8280 | 0.9289 | 0.7919 | 2974.0 ms |
| **PageGate Margin-Gated Z-Score (`tau=0.375, w1=0.40`)** | **38.9%** (`82/211`) | 0.6967 | 0.8207 | **0.8239** | 0.8256 | 0.9289 | 0.7886 | **1162.5 ms** |
| Random Routing Matched Budget (`82/211`, 200 trials) | 38.9% | 0.6950 | 0.8189 | 0.8233 | — | 0.9289 | 0.7878 | 1303.8 ms |

**Document-Clustered Paired Bootstrap 95% CIs (`n_queries=211`, `n_documents=174`, `n_boot=2000`)**:
- `PageGate` vs `ColQwen2 Only`: `Δ = +0.0021`, 95% CI `[-0.0072, +0.0116]` (4 improved, 3 regressed; CI spans 0).
- `PageGate` vs `Full Z-Score (100%)`: `Δ = -0.0025`, 95% CI `[-0.0114, +0.0064]` (preserves 99.7% of full-fusion nDCG@10 at 38.9% rerank; no statistically significant difference).
- `PageGate` vs `Naive 100% Override`: `Δ = -0.0011`, 95% CI `[-0.0136, +0.0122]`.
- `PageGate` vs `Random Matched Budget`: `Δ = +0.0006`, 95% CI `[-0.0059, +0.0076]` (directionally positive, not statistically significant at `n=211`).

### 2. True Online End-to-End Latency (`MEASURED`, Dual-Resident L4, `n=60` Held-Out Queries)

Both `ColQwen2` and `Qwen3-VL-Reranker-2B` stay resident in GPU memory (`10,427.1 MB` peak allocated VRAM, 2 warmup queries, synchronized with `torch.cuda.synchronize()`). Skipped queries **never invoke Stage-2**.

| Online E2E Policy (`n=60`, 15/domain) | Actual Stage-2 Calls | Cold Start | Warm Mean (`MEASURED`) | P50 (`MEASURED`) | P95 (`MEASURED`) | P99 (`MEASURED`*) | Throughput | Est. Cost / 1k Queries (`ESTIMATED`**) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ColQwen2 Only | `0/60` (0.0%) | 249.1 ms | 241.3 ms | 240.8 ms | 251.9 ms | 269.7 ms | 4.143 qps | $0.0469 |
| **PageGate Margin-Gated (`cal tau=0.375`)** | **`19/60` (31.7%)** | 254.5 ms | **915.7 ms (-68.7%)** | **241.2 ms (13.0x faster)** | 3303.8 ms | 3610.3 ms | **1.092 qps (3.19x)** | **$0.1780** |
| Full Z-Score Rerank | `60/60` (100.0%) | 3531.4 ms | 2923.9 ms | 3132.2 ms | 3639.1 ms | 3863.6 ms | 0.342 qps | $0.5685 |

*\*Tail note: P99 at `n=60` is directional only; P95/P99 remain governed by the Stage-2 path whenever reranking triggers on >5% of queries. \*\*Cost is `ESTIMATED` from measured GPU wall time at `$0.70/hr` L4 on-demand reference rate.*

### 3. Leave-One-Domain-Out (LODO) Generalization (`n=80` per Held-Out Domain)

| Held-Out Domain | Calibrated `(tau, w1)` on Other 3 | ColQwen2 | Naive Override | **LODO Gated** | Full Z-Score | LODO Rerank Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arxivqa` (`n=80`) | `(0.1875, 0.40)` | 0.9610 | 0.9727 | **0.9674** (+0.0064) | 0.9674 | **3.8%** |
| `docvqa` (`n=80`) | `(1.6875, 0.40)` | **0.7066** | 0.6974 | 0.7004 (-0.0062) | 0.7004 | 52.5% |
| `infovqa` (`n=80`) | `(0.1250, 0.40)` | 0.9397 | 0.9534 | **0.9460** (+0.0063) | 0.9580 | **2.5%** |
| `tabfquad` (`n=80`) | `(0.5500, 0.60)` | 0.6811 | 0.6959 | **0.6929** (+0.0118) | 0.6929 | 98.8% |

### 3b. BF16 Quantization Audit & Quantile-Normalized LODO (`PageGate-Q` / `PageGate-RQ`, `results/v2/normalized_margin_lodo.json`)

Held-out `ColQwen2` margins (`n=211`) lie on an exact `bfloat16` dyadic grid (`ulp = 0.0625`), producing a **69.1% exact-zero tie mass** on `tabfquad` and a **49x** mean scale shift across domains (`6.352` on `arxivqa` vs `0.130` on `tabfquad`). Because `0 / IQR = 0`, linear dispersion scaling (`m / IQR`) still suffers `69.1 pp` LODO trigger drift. Unlabeled tie-broken quantile gating (`PageGate-Q`) and causal rolling quantile gating (`PageGate-RQ`, `W=25`) stabilize LODO rerank rates:

| LODO Strategy (`n=211`) | Pooled nDCG@10 | Macro nDCG@10 | Mean Rerank Rate | Domain RR Range (SD) |
| :--- | :---: | :---: | :---: | :---: |
| Stage-1 `ColQwen2` (`0%`) | 0.8218 | 0.8236 | 0.0% | 0.0 pp (0.0) |
| Raw Scalar Margin (`s1 - s2`) | 0.8163 | 0.8178 | 36.5% | 98.2 pp (40.4) |
| Linear Dispersion (`m / IQR`) | 0.8158 | 0.8174 | 32.7% | 69.1 pp (32.4) |
| `PageGate-RQ` (Causal `W=25`) | 0.8259 | 0.8277 | 21.3% | 17.3 pp (6.9) |
| **`PageGate-Q` (Tie-Broken ECDF)** | **0.8300** | **0.8319** | **19.9%** (`42/211`) | **1.9 pp** (**0.8**) |

- **Document-Clustered Paired Bootstrap 95% CIs (`n=211`, `174` docs, `n_boot=2000`)**:
  - `PageGate-Q` vs `ColQwen2 Only`: `Δ = +0.0082`, 95% CI `[+0.0006, +0.0176]` (`excludes_zero = true`).
  - `PageGate-Q` vs `Matched Random (20.4%)`: `Δ = +0.0073`, 95% CI `[+0.0009, +0.0155]` (`excludes_zero = true`; confirmed across 200 tie-breaking seeds: mean `0.8300`, CI `[+0.0009, +0.0153]`).
  - `PageGate-Q` vs `Raw-Margin LODO` / `Linear-IQR LODO`: `Δ = +0.0138` (`[+0.0021, +0.0270]`) / `Δ = +0.0143` (`[+0.0029, +0.0274]`).

### 4. Historical Exploratory Pilot (`results/pareto_benchmark.json` — `REPLAYED`, In-Sample)

Retained transparently for comparison: on the smaller initial `n=80` pilot (240 pages, `rerank_limit=12`, in-sample 35th-percentile `tau=1.789`, component-timing replay `median(S1) + S2[qid]`), `ColQwen2` scored `0.8935`, `Naive 100% Override` scored `0.9085` (degrading `docvqa` `-5.03 pp`), `Full Z-Score` scored `0.9160`, and `PageGate` scored `0.9151` at `35%` rerank (`1630.2 ms` replayed mean, `-62.4%` vs `4330.9 ms` replayed full rerank).

---

## Failure cases

Detailed root-cause records live in [docs/failure_analysis.md](./docs/failure_analysis.md) and [results/v2/per_query_results.csv](./results/v2/per_query_results.csv):
1. **Unrecoverable Stage-1 misses (`7.1%` of held-out queries)**: When `ColQwen2` misses the gold page in top-8 (`Candidate Recall@8 = 92.89%`, `196/211`), no Stage-2 reranker can rescue it.
2. **Domain-level regression on `docvqa` (`-0.62 pp` LODO)**: Near-duplicate scanned forms confuse `Qwen3-VL-Reranker-2B` even under Z-score fusion (`0.7066 -> 0.7004`).
3. **Cross-domain raw-margin scale shift & BF16 zero-ties**: In LODO, a global raw scalar threshold triggers `98.8%` reranking on `tabfquad` vs `2.5%` on `infovqa`, and `bfloat16` quantization (`0.0625` step) creates a `69.1%` zero-margin tie mass on `tabfquad` that defeats `m / IQR`; `PageGate-Q` (`QuantileMarginNormalizer`) resolves this, compressing LODO trigger drift to `1.9 pp`.
4. **Bimodal P95/P99 tail latency**: Margin gating slashes mean (`-68.7%`) and P50 (`13.0x`) latency, but P95 (`3.3 s`) remains bounded by Stage-2 inference time.

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python -m benchmarks.normalized_lodo_analysis  # reproduces BF16 & PageGate-Q/RQ LODO audit
python scripts/generate_charts.py   # regenerates docs/assets/heldout_results.svg from results/v2/
python scripts/build_pages.py       # builds build/site/index.html (Pilot + Held-Out v2 explorer)
```

```python
from pagegate.router import MarginGatedRouter, RoutingConfig
from pagegate.schema import PageCandidate, PageKey

router = MarginGatedRouter(
    RoutingConfig(margin_threshold=0.375, fusion_mode="zscore_linear", stage1_weight=0.40)
)
decision = router.route(
    query="What was Q4 operating cash flow?",
    candidates=[
        PageCandidate(key=PageKey(doc_id="report_2025", page_id="p1"), stage1_score=18.4),
        PageCandidate(key=PageKey(doc_id="report_2025", page_id="p2"), stage1_score=18.2),
    ],
    stage2_score_fn=lambda q, keys: [0.41, 0.92],
)
print(decision.rerank_triggered, decision.route, decision.ranked_pages)
```

## Reproduce the benchmark

Run [notebooks/run_vidore_heldout_eval.ipynb](./notebooks/run_vidore_heldout_eval.ipynb) on a Google Colab L4 / A100 runtime. All Hugging Face dataset/model SHAs, split SHA-256 hashes, and CUDA synchronization settings are logged automatically to `results/v2/`.

## Engineering decisions

See [docs/routing_tradeoffs.md](./docs/routing_tradeoffs.md) for trade-offs between Pure Stage-1, Margin-Gated Z-Score, Full RRF, and Full Z-Score, and why dual-resident BF16 deployment (`10.18 GB` VRAM) eliminates cold model-swapping overhead.

## Limitations

- On `n=211` held-out queries, overall quality differences between policies are small and all 95% document-clustered bootstrap CIs span zero; the primary proven production benefit is **measured online latency/throughput savings (`-68.7%` mean, `3.19x` QPS)** at near-identical nDCG@10.
- Online E2E latency (`n=60`) P99 estimates are directional due to small sample size.
- Raw `s1 - s2` margin thresholds do not normalize for cross-domain score variance (exposed in LODO).

## Roadmap

- [x] Scale-normalized (`slate_std` / `slate_iqr`) and tie-broken quantile (`PageGate-Q` / `PageGate-RQ`) margin routing (`results/v2/normalized_margin_lodo.json`).
- Lightweight query-aware learned routing.
- Independent retrieval-backbone ablation (`Qwen3-VL-Embedding` vs `ColQwen2`), separated cleanly from reranking policy changes.
- Tail-latency Stage-2 timeout + candidate-budget cap for strict P99 SLAs.

## References and licenses

- **Stage-1**: `vidore/colqwen2-v1.0` (`2b6ac8fb37f4`) · **Stage-2**: `Qwen/Qwen3-VL-Reranker-2B` (`4bd860ac4f15`)
- **Datasets**: `vidore/{docvqa,infovqa,tabfquad,arxivqa}_test_subsampled` (ViDoRe benchmark)
- **License**: [MIT](./LICENSE)

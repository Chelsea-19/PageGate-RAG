# PageGate-RAG

**Margin-Gated Hybrid Visual Document RAG Router** — cutting multimodal reranker latency by **62%–67%** while outperforming naive 100% VLM reranking (**0.9151 vs. 0.9085 Strict nDCG@10**) across 4 public ViDoRe domains on an NVIDIA L4 GPU.

[![CI](https://github.com/Chelsea-19/PageGate-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/Chelsea-19/PageGate-RAG/actions/workflows/ci.yml)
[![Interactive Pareto Dashboard](https://img.shields.io/badge/Live_Demo-GitHub_Pages-38bdf8)](https://chelsea-19.github.io/PageGate-RAG/)

---

## Why PageGate-RAG?

In visual document RAG, late-interaction retrievers like **ColQwen2** (`~200 ms` per query) already resolve easy queries with a wide top-1 vs. top-2 score margin. Unconditionally sending every query through a heavy multimodal cross-encoder (**Qwen3-VL-Reranker-2B**, `~4.1 s` per 12-page slate on L4) causes two production failures:

1. **Latency & GPU Waste**: `21.6x` higher mean query latency (`200.6 ms -> 4330.9 ms`).
2. **Naive Override Degradation**: Replacing Stage-1 scores outright degrades strong visual domains (`docvqa` drops **-5.03 pp** from `0.9104 -> 0.8601`; `arxivqa` drops **-0.98 pp** from `0.8943 -> 0.8845`).

**PageGate-RAG** solves both with two simple, auditable systems primitives:
- **Top-1/Top-2 Margin Gate (`s_1 - s_2 < tau`)**: Only invoke the Stage-2 VLM reranker when Stage-1 ColQwen2 is genuinely uncertain, with an optional `min_stage1_confidence` insufficient-evidence refusal guard.
- **Z-Score Hybrid Fusion (`w * z_stage1 + (1 - w) * z_stage2`)**: When Stage-2 runs, combine normalized Stage-1 and Stage-2 evidence instead of blindly overwriting Stage-1.

```
Query ──► Stage-1 ColQwen2 (~201 ms, top-12 pages)
              │
              ▼
        margin = s1 - s2
         ├── margin >= tau (65% of queries) ──► Fast Path Return (201 ms)
         └── margin <  tau (35% of queries) ──► Stage-2 Qwen3-VL-Reranker-2B (~7.1 GB VRAM)
                                                       │
                                                       ▼
                                                Z-Score Score Fusion (w=0.6)
```

---

## Real NVIDIA L4 Benchmark (4 ViDoRe Domains, 240 Pages, 80 Queries)

All numbers below come directly from [results/pareto_benchmark.json](./results/pareto_benchmark.json), produced by [notebooks/run_vidore_pareto_eval.ipynb](./notebooks/run_vidore_pareto_eval.ipynb) on an **NVIDIA L4 (22.0 GB, BF16)** with pinned Hugging Face revisions:

- **Stage-1 Retriever**: `vidore/colqwen2-v1.0` (`2b6ac8fb37f4`) — `200.6 ms` median query latency
- **Stage-2 Reranker**: `Qwen/Qwen3-VL-Reranker-2B` (`4bd860ac4f15`) — `7,142.2 MB` peak VRAM, reranking top-12 candidates per query
- **Unified Multi-Domain Corpus**: 240 unique page images + 80 queries (20 per domain) across `vidore/docvqa_test_subsampled` (`49bf8f13`), `vidore/infovqa_test_subsampled` (`f793e830`), `vidore/tabfquad_test_subsampled` (`16c8e633`), and `vidore/arxivqa_test_subsampled` (`b8a10681`).

### Policy Comparison

| Policy | Rerank Rate | Strict nDCG@1 | Strict nDCG@10 | Macro Recall@10 | MRR@10 | Mean Latency | Speedup vs. Full Rerank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Stage-1 ColQwen2 (`0%`) | 0.0% | 0.8125 | 0.8935 | 0.9625 | 0.8707 | **200.6 ms** | 21.6x |
| Naive Full Rerank Override (`100%` Qwen3-VL) | 100.0% | **0.8375** | 0.9085 | 0.9750 | 0.8871 | 4330.9 ms | 1.0x |
| Full RRF Fusion (`100%`) | 100.0% | 0.8250 | 0.9063 | **0.9875** | 0.8800 | 4330.9 ms | 1.0x |
| Full Z-Score Fusion (`100%`) | 100.0% | 0.8250 | **0.9160** | **0.9875** | **0.8917** | 4330.9 ms | 1.0x |
| **PageGate Margin-Gated Fusion (`tau=1.789`)** | **35.0%** | 0.8250 | **0.9151** | **0.9875** | **0.8906** | **1630.2 ms** | **2.66x (-62.4%)** |

### Latency–Quality Pareto Operating Points

| Margin Threshold (`tau`) | Rerank Rate | Strict nDCG@10 | MRR@10 | Mean Latency | Note |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0.000` | 0% | 0.8935 | 0.8707 | 200.6 ms | Pure Stage-1 floor |
| `0.231` | 15% | 0.8981 | 0.8770 | 804.1 ms | Ultra-low-latency tier |
| `1.419` | **30%** | **0.9151** | **0.8906** | **1420.3 ms** | **3.05x faster (-67.2%)**, beats Naive 100% Override |
| `3.097` | **45%** | **0.9160** | **0.8917** | **2053.3 ms** | **2.11x faster (-52.6%)**, **zero quality loss** vs. 100% Z-Score |
| `999.0` | 100% | 0.9160 | 0.8917 | 4330.9 ms | Full Z-Score Fusion ceiling |

### Automatic Domain-Adaptive Routing & Failure Audit

Without any domain classifier or labels, the ColQwen2 score margin automatically allocates more VLM reranking compute to harder table/document layouts:

| Domain (`n=20` each) | Stage-1 nDCG@10 | Naive 100% Override | **PageGate (35% global)** | Auto Rerank Rate | Takeaway |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `infovqa` | 1.0000 | 1.0000 | **1.0000** | **20%** | Confident visual layout — skips 80% of reranks |
| `arxivqa` | 0.8943 | 0.8845 (-0.98 pp) | **0.8965** | **25%** | Avoids naive override regression |
| `docvqa` | 0.9104 | 0.8601 (-5.03 pp) | **0.9446 (+3.42 pp)** | **40%** | **+8.45 pp over Naive Override** via Z-Score fusion |
| `tabfquad` | 0.7693 | **0.8893** (+12.00 pp) | 0.8193 (+5.00 pp) | **55%** | Automatically triples rerank rate on dense tables |

> **Honest Trade-Off**: On `tabfquad` (dense French financial tables), pure `Qwen3-VL-Reranker-2B` override (`0.8893`) outperforms fixed `stage1_weight=0.6` fusion (`0.8193`), because Stage-1 ColQwen2 struggles more on fine-grained numeric table cells. A natural next step is calibrating per-query `stage1_weight` inversely with Stage-1 margin so extremely low-margin table queries trust Stage-2 more heavily.

---

## Architecture & Repository Layout

```text
pagegate/
  schema.py       # Strict cross-doc PageKey, PageCandidate, and CorpusPage records
  router.py       # MarginGatedRouter + Z-score / RRF / override fusion + refusal/error handling
  evaluator.py    # Strict nDCG@K, Macro Recall@K, MRR@K, Pareto frontier sweep & doc-clustered bootstrap
  service.py      # Deterministic JSON routing service handler + FastAPI app factory
scripts/
  build_pages.py  # Generates interactive SVG Pareto & domain audit GitHub Pages site in build/site/
notebooks/
  run_vidore_pareto_eval.ipynb  # Reproducible Colab L4 4-domain ViDoRe benchmark
results/
  pareto_benchmark.json         # Pinned real L4 experimental output
tests/
  test_pagegate.py              # Unit tests for margin gating, refusal/error paths, Z-score fusion, strict nDCG
```

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
python scripts/build_pages.py   # builds build/site/index.html from results/pareto_benchmark.json
```

### Example: Using `MarginGatedRouter`

```python
from pagegate.router import MarginGatedRouter, RoutingConfig
from pagegate.schema import PageCandidate, PageKey

router = MarginGatedRouter(
    RoutingConfig(margin_threshold=1.789, fusion_mode="zscore_linear", stage1_weight=0.6)
)
decision = router.route(
    query="What was Q4 operating cash flow?",
    candidates=[
        PageCandidate(key=PageKey(doc_id="report_2025", page_id="p1"), stage1_score=18.4),
        PageCandidate(key=PageKey(doc_id="report_2025", page_id="p2"), stage1_score=17.9),
    ],
    stage2_score_fn=lambda q, keys: [0.41, 0.92],
)
print(decision.rerank_triggered, decision.route, decision.ranked_pages)
```

## License

MIT

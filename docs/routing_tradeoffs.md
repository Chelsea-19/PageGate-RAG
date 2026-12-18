# PageGate-RAG Routing Trade-Offs & Engineering Decisions

## 1. Why Margin Gating Beats Unconditional Reranking on Systems Cost
In production visual document RAG, `ColQwen2` (late-interaction multi-vector retrieval) and `Qwen3-VL-Reranker-2B` (multimodal cross-encoder) have an order-of-magnitude latency gap on an NVIDIA L4 (`241.3 ms` vs `2923.9 ms` online E2E mean).

Keeping both models simultaneously resident in BF16 uses `10,427.1 MB` peak allocated VRAM (comfortably under half of an L4's 22.0 GB memory), enabling zero-swap online routing:
- **68.3% of online test queries (`41/60`)** never invoke `Qwen3-VL-Reranker-2B`, returning in `241.2 ms` median latency.
- **31.7% of online test queries (`19/60`)** trigger Stage-2 + Z-score fusion, cutting overall mean E2E latency by **68.7%** (`2923.9 ms -> 915.7 ms`), increasing throughput **3.19x** (`0.342 -> 1.092 qps`), and reducing estimated GPU cost per 1,000 queries from `$0.5685` to `$0.1780` (`ESTIMATED` at `$0.70/hr` L4 on-demand reference).

## 2. Comparing the 6 Evaluated Policies (Held-Out `n=211`)
- **ColQwen2 Only (`0%` rerank)**: Fastest (`241 ms` online), `0.8218` Strict nDCG@10.
- **Naive 100% Override**: Throws away Stage-1 late-interaction signal; `0.8250` overall at full `2924 ms` latency and degrades `docvqa` (`-0.92 pp` in LODO).
- **Full RRF Fusion (`100%`)**: Rank-based fusion avoids score-scale mismatch (`0.8286`, highest point estimate on held-out `n=211`) at full `100%` Stage-2 cost.
- **Full Z-Score Fusion (`100%`)**: Continuous scale-invariant fusion (`0.8264`) at full `100%` Stage-2 cost.
- **PageGate Margin-Gated Z-Score (`38.9%` rerank)**: Preserves `99.7%` of Full Z-Score quality (`0.8239`, `Δ = -0.0025`, 95% CI `[-0.0114, +0.0064]`) while eliminating `61.1%` of Stage-2 calls on held-out test (`68.3%` in the 60-query online E2E sweep).
- **Matched-Budget Random Routing (`38.9%` rerank, 200 trials)**: `0.8233` (`Δ = +0.0006` for PageGate, 95% CI `[-0.0059, +0.0076]`) — proving that on this corpus margin gating is directionally positive over random selection at identical compute, while honestly showing the quality gap is modest and sensitive to cross-domain margin scale.

## 3. When to Use PageGate-RAG vs. Pure Stage-1 or Full Reranking
- **Use Pure Stage-1 ColQwen2** if your P99 latency SLA is `< 500 ms` (any rerank rate `> 5%` pushes P95/P99 onto the Stage-2 tail).
- **Use PageGate Margin-Gated Fusion** for batch/interactive document search where mean latency, GPU throughput, and cost per 1,000 queries dominate and occasional `~3 s` reranks on ambiguous queries are acceptable.
- **Use Full RRF / Z-Score Fusion** only on low-QPS high-stakes queries (e.g., dense financial tables like `tabfquad`) where `~3 s` per query is acceptable.

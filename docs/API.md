# Adaptive retrieval API and CPU HTTP measurements

Python 3.11 or 3.12. Install the release and check the CLI.

```sh
python -m pip install https://github.com/Chelsea-19/PageGate-RAG/releases/download/v0.3.0/pagegate_rag-0.3.0-py3-none-any.whl
pagegate-replay --help
```

### Route a query

```python
from pagegate.adaptive import AdaptiveRouter, scored_documents, llama_nodes, TextCrossEncoder

# store returns (Document, similarity) pairs with doc_id and page_id metadata.
retrieve = scored_documents(store.similarity_search_with_relevance_scores)
# Alternatively use retrieve = llama_nodes(index.as_retriever())
model = TextCrossEncoder("tiny", documents)  # mapping of normalized PageKey to text
router = AdaptiveRouter(retrieve, model, reference=calibration_margins, budget=.2)
response = router.search("invoice payment")
```

Use higher-is-better scores. Estimate top-two margins on separate traffic. Budget is a quantile target and can drift. Inspect status and rerank_triggered. For custom models supply a callable returning one score per key in input order.

### Reproduce the [loopback HTTP measurement](http-cpu.json)

From the checkout run `python -m pip install ".[benchmark]"`, then

```sh
python -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-TinyBERT-L-2-v2',revision='81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc',allow_patterns=['*.json','vocab.txt','model.safetensors'],local_dir='tiny')"
python -m benchmarks.http_cpu tiny
```

After warmup, ten synthetic text queries repeated five times at concurrency four produced 187.15 requests/s with 15 reranks versus 123.77 with all 50. P95 rose from 37.71 to 45.93 ms. This small CPU run measures service overhead and throughput only. The L4 visual experiment uses different models and inputs.

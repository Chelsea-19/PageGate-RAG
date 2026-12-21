"""Read-only PageGate-Q integration for scored retrieval callbacks."""
import math
from .router import MarginGatedRouter, RoutingConfig, QuantileMarginNormalizer, compute_stage1_margin
from .schema import PageCandidate, normalize_page_key


class AdaptiveRouter:
    """retrieve(query) yields PageCandidate, rerank(query, keys) returns aligned scores."""

    def __init__(self, retrieve, rerank, *, reference, budget=0.2):
        margins = list(reference)
        if not 0 <= budget <= 1 or any(m < 0 or not math.isfinite(m) for m in margins):
            raise ValueError("Expected a fraction and finite nonnegative reference margins")
        self.normalizer = QuantileMarginNormalizer(margins)
        self.retrieve, self.rerank, self.budget = retrieve, rerank, budget

    def search(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Empty query")
        pages = sorted(self.retrieve(query), key=lambda p: -p.stage1_score)
        if len({p.key for p in pages}) != len(pages):
            raise ValueError("Duplicate page")
        margin = compute_stage1_margin(pages) if len(pages) >= 2 else None
        q = self.normalizer.transform(margin, qid=query) if margin is not None else None
        enabled = q is not None and (self.budget == 1 or q < self.budget)
        gate = MarginGatedRouter(RoutingConfig(margin_threshold=math.inf if enabled else 0))
        result = gate.route(query, pages, stage2_score_fn=self.rerank).to_dict()
        return dict(result, quantile=q, budget=self.budget)


def scored_documents(search):
    """Adapt (LangChain Document, similarity) pairs, with higher scores better."""
    def retrieve(query):
        for doc, score in search(query):
            yield PageCandidate(normalize_page_key(doc.metadata["doc_id"], doc.metadata["page_id"]), float(score))
    return retrieve


def llama_nodes(retriever):
    """Adapt LlamaIndex NodeWithScore objects carrying document and page IDs."""
    return scored_documents(lambda q: ((item.node, item.score) for item in retriever.retrieve(q)))


class TextCrossEncoder:
    """Text-only local Transformers model. Weights are loaded from a user-supplied folder."""
    def __init__(self, path, documents):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.docs = documents
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True).eval()
        if self.model.config.num_labels != 1:
            raise ValueError("Expected one logit per pair")

    def __call__(self, query, keys):
        import torch
        inputs = self.tokenizer([query] * len(keys), [self.docs[k] for k in keys],
                                truncation=True, padding=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            return self.model(**inputs).logits[:, 0].tolist()


"""PageGate-RAG: Confidence-gated adaptive multimodal document RAG router and score fusion service."""

from .evaluator import (
    document_clustered_bootstrap,
    evaluate_policies_pareto,
    evaluate_ranking,
    summarize_by_domain,
)
from .router import (
    MarginGatedRouter,
    RoutingConfig,
    RoutingDecision,
    fuse_rrf,
    fuse_zscore_linear,
)
from .schema import PageCandidate, PageKey, QuerySnapshot, normalize_page_key

__all__ = [
    "MarginGatedRouter",
    "PageCandidate",
    "PageKey",
    "QuerySnapshot",
    "RoutingConfig",
    "RoutingDecision",
    "document_clustered_bootstrap",
    "evaluate_policies_pareto",
    "evaluate_ranking",
    "fuse_rrf",
    "fuse_zscore_linear",
    "normalize_page_key",
    "summarize_by_domain",
]

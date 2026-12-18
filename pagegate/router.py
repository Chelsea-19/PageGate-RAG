"""Margin-Gated Adaptive Visual RAG Router and calibrated Stage-1 + Stage-2 score fusion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import statistics
import time
from typing import Any, Callable, Literal, Sequence

from .schema import PageCandidate, PageKey

FusionMode = Literal["override", "rrf", "zscore_linear"]


@dataclass(frozen=True)
class RoutingConfig:
    """Configuration for margin-gated Stage-2 reranking and evidence refusal."""

    margin_threshold: float = 1.5
    fusion_mode: FusionMode = "zscore_linear"
    stage1_weight: float = 0.55
    rrf_k: int = 10
    min_stage1_confidence: float | None = None
    top_k_return: int = 10

    def __post_init__(self) -> None:
        if self.margin_threshold < 0:
            raise ValueError("margin_threshold must be non-negative")
        if not (0.0 <= self.stage1_weight <= 1.0):
            raise ValueError("stage1_weight must be in [0, 1]")
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")


@dataclass(frozen=True)
class RoutingDecision:
    status: Literal["ok", "insufficient_evidence", "oom", "timeout", "missing_page", "error"]
    route: Literal["bypassed_high_confidence", "reranked_fused", "reranked_override", "refused", "failed"]
    stage1_margin: float | None
    rerank_triggered: bool
    ranked_pages: list[dict[str, Any]]
    latency_ms: float
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _zscore(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    mean = statistics.fmean(values)
    if len(values) < 2:
        return [0.0 for _ in values]
    stdev = statistics.pstdev(values)
    if stdev < 1e-9:
        return [0.0 for _ in values]
    return [(v - mean) / stdev for v in values]


def fuse_zscore_linear(
    stage1_scores: Sequence[float],
    stage2_scores: Sequence[float],
    *,
    stage1_weight: float = 0.55,
) -> list[float]:
    """Scale-invariant Z-score fusion preserving Stage-1 late-interaction signal alongside Stage-2."""
    if len(stage1_scores) != len(stage2_scores):
        raise ValueError("Stage-1 and Stage-2 score lists must have identical length")
    z1 = _zscore(stage1_scores)
    z2 = _zscore(stage2_scores)
    w2 = 1.0 - stage1_weight
    return [stage1_weight * a + w2 * b for a, b in zip(z1, z2)]


def fuse_rrf(
    stage1_scores: Sequence[float],
    stage2_scores: Sequence[float],
    *,
    rrf_k: int = 10,
    stage1_weight: float = 0.55,
) -> list[float]:
    """Weighted Reciprocal Rank Fusion over Stage-1 and Stage-2 candidate orderings."""
    n = len(stage1_scores)
    if n != len(stage2_scores):
        raise ValueError("Stage-1 and Stage-2 score lists must have identical length")
    order1 = sorted(range(n), key=lambda i: -stage1_scores[i])
    order2 = sorted(range(n), key=lambda i: -stage2_scores[i])
    rank1 = {idx: r for r, idx in enumerate(order1, start=1)}
    rank2 = {idx: r for r, idx in enumerate(order2, start=1)}
    w2 = 1.0 - stage1_weight
    return [stage1_weight / (rrf_k + rank1[i]) + w2 / (rrf_k + rank2[i]) for i in range(n)]


def compute_stage1_margin(candidates: Sequence[PageCandidate]) -> float | None:
    """Top-1 minus Top-2 Stage-1 retrieval score margin (higher = more confident)."""
    if not candidates:
        return None
    if len(candidates) == 1:
        return float("inf")
    ordered = sorted((c.stage1_score for c in candidates), reverse=True)
    return float(ordered[0] - ordered[1])


class MarginGatedRouter:
    """Routes high-confidence queries directly through Stage-1 and sends ambiguous queries to Stage-2 + fusion."""

    def __init__(self, config: RoutingConfig | None = None) -> None:
        self.config = config or RoutingConfig()

    def route(
        self,
        query: str,
        candidates: Sequence[PageCandidate],
        *,
        stage2_score_fn: Callable[[str, Sequence[PageKey]], Sequence[float]] | None = None,
    ) -> RoutingDecision:
        t0 = time.perf_counter()
        if not candidates:
            return RoutingDecision(
                status="insufficient_evidence",
                route="refused",
                stage1_margin=None,
                rerank_triggered=False,
                ranked_pages=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reason="empty_candidate_pool",
            )

        ordered_cands = sorted(candidates, key=lambda c: -c.stage1_score)
        s1_scores = [c.stage1_score for c in ordered_cands]
        margin = compute_stage1_margin(ordered_cands)

        if self.config.min_stage1_confidence is not None and s1_scores[0] < self.config.min_stage1_confidence:
            return RoutingDecision(
                status="insufficient_evidence",
                route="refused",
                stage1_margin=round(margin, 6) if margin is not None and math.isfinite(margin) else None,
                rerank_triggered=False,
                ranked_pages=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reason="below_min_stage1_confidence",
            )

        need_rerank = (margin is not None and margin < self.config.margin_threshold) and (stage2_score_fn is not None)
        if not need_rerank:
            ranked = [
                {
                    "rank": r,
                    "doc_id": c.key.doc_id,
                    "page_id": c.key.page_id,
                    "score": round(c.stage1_score, 6),
                }
                for r, c in enumerate(ordered_cands[: self.config.top_k_return], start=1)
            ]
            return RoutingDecision(
                status="ok",
                route="bypassed_high_confidence",
                stage1_margin=round(margin, 6) if margin is not None and math.isfinite(margin) else None,
                rerank_triggered=False,
                ranked_pages=ranked,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        keys = [c.key for c in ordered_cands]
        try:
            s2_raw = [float(v) for v in stage2_score_fn(query, keys)]
            if len(s2_raw) != len(keys) or any(not math.isfinite(v) for v in s2_raw):
                raise ValueError("invalid_stage2_scores")
        except FileNotFoundError:
            return RoutingDecision(
                status="missing_page",
                route="failed",
                stage1_margin=round(margin, 6) if margin is not None and math.isfinite(margin) else None,
                rerank_triggered=True,
                ranked_pages=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reason="missing_page_image",
            )
        except TimeoutError:
            return RoutingDecision(
                status="timeout",
                route="failed",
                stage1_margin=round(margin, 6) if margin is not None and math.isfinite(margin) else None,
                rerank_triggered=True,
                ranked_pages=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reason="stage2_timeout",
            )
        except MemoryError:
            return RoutingDecision(
                status="oom",
                route="failed",
                stage1_margin=round(margin, 6) if margin is not None and math.isfinite(margin) else None,
                rerank_triggered=True,
                ranked_pages=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reason="stage2_oom",
            )
        except Exception as exc:
            return RoutingDecision(
                status="error",
                route="failed",
                stage1_margin=round(margin, 6) if margin is not None and math.isfinite(margin) else None,
                rerank_triggered=True,
                ranked_pages=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                reason=type(exc).__name__,
            )

        if self.config.fusion_mode == "override":
            final_scores = s2_raw
            route_label: Literal["reranked_fused", "reranked_override"] = "reranked_override"
        elif self.config.fusion_mode == "rrf":
            final_scores = fuse_rrf(s1_scores, s2_raw, rrf_k=self.config.rrf_k, stage1_weight=self.config.stage1_weight)
            route_label = "reranked_fused"
        else:
            final_scores = fuse_zscore_linear(s1_scores, s2_raw, stage1_weight=self.config.stage1_weight)
            route_label = "reranked_fused"

        order = sorted(range(len(ordered_cands)), key=lambda i: -final_scores[i])
        ranked = [
            {
                "rank": r,
                "doc_id": ordered_cands[i].key.doc_id,
                "page_id": ordered_cands[i].key.page_id,
                "score": round(final_scores[i], 6),
                "stage1_score": round(s1_scores[i], 6),
                "stage2_score": round(s2_raw[i], 6),
            }
            for r, i in enumerate(order[: self.config.top_k_return], start=1)
        ]
        return RoutingDecision(
            status="ok",
            route=route_label,
            stage1_margin=round(margin, 6) if margin is not None and math.isfinite(margin) else None,
            rerank_triggered=True,
            ranked_pages=ranked,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

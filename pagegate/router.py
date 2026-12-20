"""Margin-Gated Adaptive Visual RAG Router and calibrated Stage-1 + Stage-2 score fusion."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import math
import statistics
import time
from typing import Any, Callable, Literal, Sequence

from .schema import PageCandidate, PageKey

FusionMode = Literal["override", "rrf", "zscore_linear"]
MarginMode = Literal["raw", "slate_std", "slate_iqr"]


@dataclass(frozen=True)
class RoutingConfig:
    """Configuration for margin-gated Stage-2 reranking and evidence refusal."""

    margin_threshold: float = 1.5
    margin_mode: MarginMode = "raw"
    norm_eps: float = 1e-6
    fusion_mode: FusionMode = "zscore_linear"
    stage1_weight: float = 0.55
    rrf_k: int = 10
    min_stage1_confidence: float | None = None
    top_k_return: int = 10

    def __post_init__(self) -> None:
        if self.margin_threshold < 0:
            raise ValueError("margin_threshold must be non-negative")
        if self.margin_mode not in ("raw", "slate_std", "slate_iqr"):
            raise ValueError(f"Unsupported margin_mode: {self.margin_mode!r}")
        if self.norm_eps <= 0:
            raise ValueError("norm_eps must be positive")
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


def _linear_percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def compute_stage1_margin(
    candidates: Sequence[PageCandidate],
    *,
    mode: MarginMode = "raw",
    eps: float = 1e-6,
) -> float | None:
    """Compute Stage-1 retrieval margin in raw or candidate-slate dispersion-normalized units.

    Modes:
    - 'raw': s1 - s2
    - 'slate_std': (s1 - s2) / (pstdev(top_L) + eps), invariant to positive affine shifts s -> a*s + b (a > 0)
    - 'slate_iqr': (s1 - s2) / (max(IQR(top_L), pstdev(top_L)) + eps), outlier-robust affine-invariant margin
    """
    if not candidates:
        return None
    if len(candidates) == 1:
        return float("inf")
    ordered = sorted((c.stage1_score for c in candidates), reverse=True)
    raw_gap = float(ordered[0] - ordered[1])
    if mode == "raw":
        return raw_gap
    stdev = statistics.pstdev(ordered)
    if mode == "slate_std":
        return raw_gap / (stdev + eps) if stdev > eps else 0.0
    if mode == "slate_iqr":
        asc = list(reversed(ordered))
        iqr = _linear_percentile(asc, 0.75) - _linear_percentile(asc, 0.25)
        scale = max(iqr, stdev)
        return raw_gap / (scale + eps) if scale > eps else 0.0
    raise ValueError(f"Unsupported margin mode: {mode!r}")


def tie_break_uniform(identifier: str, *, seed: int = 0) -> float:
    """Deterministic SHA-256 uniform pseudo-random scalar in (0, 1) for BF16 quantized score ties."""
    payload = f"{seed}:{identifier}".encode("utf-8")
    h = int(hashlib.sha256(payload).hexdigest()[:8], 16)
    return (h + 0.5) / float(2**32)


class QuantileMarginNormalizer:
    """Unlabeled empirical quantile normalizer with deterministic tie-breaking for BF16-quantized margins."""

    def __init__(self, reference_margins: Sequence[float], *, seed: int = 0) -> None:
        if not reference_margins:
            raise ValueError("reference_margins must be non-empty")
        self._ref = tuple(sorted(float(m) for m in reference_margins))
        self._seed = seed

    def transform(self, margin: float, *, qid: str = "") -> float:
        u = tie_break_uniform(qid, seed=self._seed) if qid else 0.5
        less = sum(1 for v in self._ref if v < margin - 1e-12)
        eq = sum(1 for v in self._ref if abs(v - margin) <= 1e-12)
        return float((less + u * eq) / len(self._ref))


class RollingQuantileNormalizer:
    """Strictly causal sliding-window quantile normalizer requiring zero domain labels or future lookahead."""

    def __init__(
        self,
        *,
        window_size: int = 25,
        prior_margins: Sequence[float] = (0.0, 0.5, 2.0, 6.0),
        seed: int = 0,
    ) -> None:
        if window_size < 4:
            raise ValueError("window_size must be >= 4")
        self._buf: deque[float] = deque((float(x) for x in prior_margins), maxlen=window_size)
        self._seed = seed

    def observe_and_transform(self, margin: float, *, qid: str = "") -> float:
        u = tie_break_uniform(qid, seed=self._seed) if qid else 0.5
        less = sum(1 for v in self._buf if v < margin - 1e-12)
        eq = sum(1 for v in self._buf if abs(v - margin) <= 1e-12)
        q_hat = float((less + u * (eq + 1.0)) / (len(self._buf) + 1.0))
        self._buf.append(float(margin))
        return q_hat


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
        margin = compute_stage1_margin(
            ordered_cands,
            mode=self.config.margin_mode,
            eps=self.config.norm_eps,
        )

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

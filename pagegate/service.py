"""Optional FastAPI / JSON tool endpoint for Margin-Gated Visual RAG routing."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from .router import MarginGatedRouter, RoutingConfig
from .schema import PageCandidate, PageKey, normalize_page_key


def handle_rerank_request(
    payload: dict[str, Any],
    *,
    router: MarginGatedRouter | None = None,
    stage2_score_fn: Callable[[str, Sequence[PageKey]], Sequence[float]] | None = None,
) -> dict[str, Any]:
    """Framework-agnostic JSON handler (can be mounted in FastAPI, Starlette, or an MCP tool)."""
    query = str(payload.get("query") or "").strip()
    if not query:
        return {"status": "error", "route": "failed", "reason": "empty_query", "ranked_pages": []}
    raw_cands = payload.get("candidates")
    if not isinstance(raw_cands, list):
        return {"status": "error", "route": "failed", "reason": "candidates_must_be_list", "ranked_pages": []}
    try:
        cands = [
            PageCandidate(
                key=normalize_page_key(str(item["doc_id"]), item["page_id"]),
                stage1_score=float(item["stage1_score"]),
            )
            for item in raw_cands
        ]
    except (KeyError, ValueError, TypeError) as exc:
        return {"status": "error", "route": "failed", "reason": f"invalid_candidate:{type(exc).__name__}", "ranked_pages": []}

    active_router = router or MarginGatedRouter(RoutingConfig())
    return active_router.route(query, cands, stage2_score_fn=stage2_score_fn).to_dict()


def create_fastapi_app(
    *,
    router: MarginGatedRouter | None = None,
    stage2_score_fn: Callable[[str, Sequence[PageKey]], Sequence[float]] | None = None,
):
    """Create a FastAPI ASGI app exposing /health and /v1/rerank when fastapi is installed."""
    from fastapi import FastAPI

    app = FastAPI(title="PageGate-RAG Router", version="0.1.0")
    active_router = router or MarginGatedRouter(RoutingConfig())

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "margin_threshold": active_router.config.margin_threshold,
            "fusion_mode": active_router.config.fusion_mode,
        }

    @app.post("/v1/rerank")
    def rerank(payload: dict[str, Any]) -> dict[str, Any]:
        return handle_rerank_request(payload, router=active_router, stage2_score_fn=stage2_score_fn)

    return app

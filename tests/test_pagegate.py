"""Offline test suite for PageGate-RAG routing, fusion, domain audit, and JSON service."""

from __future__ import annotations

import pytest

from pagegate import (
    MarginGatedRouter,
    PageCandidate,
    QuerySnapshot,
    RoutingConfig,
    document_clustered_bootstrap,
    evaluate_policies_pareto,
    evaluate_ranking,
    fuse_rrf,
    fuse_zscore_linear,
    normalize_page_key,
    summarize_by_domain,
)
from pagegate.service import handle_rerank_request


def test_cross_doc_page_key_and_margin_gated_bypass():
    k1 = normalize_page_key("DocA.PDF", 3)
    k2 = normalize_page_key("DocB.pdf", 3)
    assert k1 != k2 and k1.doc_id == "DocA" and k1.page_id == "3"

    router = MarginGatedRouter(RoutingConfig(margin_threshold=1.5, fusion_mode="zscore_linear"))
    # High margin (10.0 - 5.0 = 5.0 >= 1.5) -> bypasses Stage-2 completely!
    cands_easy = [
        PageCandidate(k1, 10.0),
        PageCandidate(k2, 5.0),
    ]
    dec_easy = router.route(
        "Revenue Q4?",
        cands_easy,
        stage2_score_fn=lambda _q, _k: pytest.fail("High-confidence query should bypass Stage-2"),
    )
    assert dec_easy.status == "ok"
    assert dec_easy.route == "bypassed_high_confidence"
    assert dec_easy.rerank_triggered is False

    # Low margin (10.0 - 9.8 = 0.2 < 1.5) among 3 pages -> triggers Stage-2 and fuses scores!
    k3 = normalize_page_key("DocC.pdf", 1)
    cands_hard = [PageCandidate(k1, 10.0), PageCandidate(k2, 9.8), PageCandidate(k3, 1.0)]
    dec_hard = router.route("Revenue Q4?", cands_hard, stage2_score_fn=lambda _q, _k: [0.1, 0.95, 0.1])
    assert dec_hard.status == "ok"
    assert dec_hard.route == "reranked_fused"
    assert dec_hard.rerank_triggered is True
    assert dec_hard.ranked_pages[0]["doc_id"] == "DocB"


def test_fusion_modes_and_refusal_on_empty_or_missing_page():
    z = fuse_zscore_linear([10.0, 9.0, 8.0], [0.1, 0.9, 0.2], stage1_weight=0.4)
    assert z[1] > z[0]
    r = fuse_rrf([10.0, 9.0, 8.0], [0.1, 0.9, 0.2], rrf_k=10, stage1_weight=0.4)
    assert r[1] > r[2]

    empty = handle_rerank_request({"query": "Q", "candidates": []})
    assert empty["status"] == "insufficient_evidence"

    missing = handle_rerank_request(
        {
            "query": "Q",
            "candidates": [
                {"doc_id": "D1", "page_id": "1", "stage1_score": 5.0},
                {"doc_id": "D1", "page_id": "2", "stage1_score": 4.9},
            ],
        },
        router=MarginGatedRouter(RoutingConfig(margin_threshold=1.0)),
        stage2_score_fn=lambda _q, _k: (_ for _ in ()).throw(FileNotFoundError("missing page")),
    )
    assert missing["status"] == "missing_page"


def test_pareto_sweep_domain_audit_and_doc_clustered_bootstrap():
    snaps = [
        QuerySnapshot.from_dict(
            {
                "qid": "q1",
                "domain": "finance",
                "doc_id": "Fin1.pdf",
                "query": "Margin?",
                "gold_page_ids": ["1"],
                "candidates": [
                    {"doc_id": "Fin1.pdf", "page_id": "1", "stage1_score": 18.0},
                    {"doc_id": "Fin1.pdf", "page_id": "2", "stage1_score": 12.0},
                ],
            }
        ),
        QuerySnapshot.from_dict(
            {
                "qid": "q2",
                "domain": "biomedical",
                "doc_id": "Med1.pdf",
                "query": "Endpoint?",
                "gold_page_ids": ["2"],
                "candidates": [
                    {"doc_id": "Med1.pdf", "page_id": "1", "stage1_score": 11.2},
                    {"doc_id": "Med1.pdf", "page_id": "2", "stage1_score": 11.0},
                ],
            }
        ),
    ]
    # Naive override degrades q1 (high margin!) while helping q2 (low margin!).
    s2 = {"q1": [0.2, 0.9], "q2": [0.1, 0.95]}
    naive = evaluate_ranking(snaps, s2, config=RoutingConfig(margin_threshold=999.0, fusion_mode="override"), limit=2, k=1)
    gated = evaluate_ranking(snaps, s2, config=RoutingConfig(margin_threshold=1.0, fusion_mode="zscore_linear", stage1_weight=0.4), limit=2, k=1)
    assert naive["strict"]["ndcg"] == 0.5
    assert gated["strict"]["ndcg"] == 1.0
    assert gated["rerank_rate"] == 0.5
    assert summarize_by_domain(naive)["degraded_domains"] == ["finance"]
    assert summarize_by_domain(gated)["degraded_domains"] == []

    ci = document_clustered_bootstrap(naive, gated, n_boot=200, seed=5)
    assert ci["mean_delta_b_minus_a"] == 0.5
    pareto = evaluate_policies_pareto(snaps, s2, margin_grid=[0.0, 1.0, 10.0], limit=2, k=1, stage1_weight=0.4)
    assert [p["rerank_rate"] for p in pareto] == [0.0, 0.5, 1.0]

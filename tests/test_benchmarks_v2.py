"""Tests for PageGate-RAG v2 benchmark hardening (disjoint splits, calibration, LODO, E2E skipping)."""

from __future__ import annotations

from benchmarks.benchmark_e2e_latency import run_online_e2e_benchmark
from benchmarks.bootstrap_analysis import paired_doc_clustered_bootstrap
from benchmarks.calibrate_router import calibrate_on_split
from benchmarks.evaluate_heldout import evaluate_heldout_suite
from benchmarks.prepare_splits import build_document_disjoint_split
from pagegate.router import RoutingConfig
from pagegate.schema import PageCandidate, PageKey, QuerySnapshot


def _make_synthetic_dataset():
    records = []
    snaps = []
    s2 = {}
    for dom in ("docvqa", "infovqa", "tabfquad", "arxivqa"):
        for d in range(8):
            doc_id = f"{dom}__doc_{d:02d}"
            for q in range(2):
                qid = f"{doc_id}_q{q}"
                gold_pid = f"p{q}"
                records.append({"qid": qid, "domain": dom, "doc_id": doc_id, "query": f"Find value {qid}", "gold_page_ids": [gold_pid]})
                # Half have narrow margin (Stage-2 rescues gold), half have wide margin (Stage-1 already right).
                if (d + q) % 2 == 0:
                    cands = [
                        PageCandidate(key=PageKey(doc_id=doc_id, page_id="wrong"), stage1_score=10.2),
                        PageCandidate(key=PageKey(doc_id=doc_id, page_id=gold_pid), stage1_score=10.0),
                        PageCandidate(key=PageKey(doc_id=doc_id, page_id="other"), stage1_score=7.0),
                    ]
                    s2[qid] = [0.1, 0.95, 0.05]
                else:
                    cands = [
                        PageCandidate(key=PageKey(doc_id=doc_id, page_id=gold_pid), stage1_score=15.0),
                        PageCandidate(key=PageKey(doc_id=doc_id, page_id="wrong"), stage1_score=9.0),
                        PageCandidate(key=PageKey(doc_id=doc_id, page_id="other"), stage1_score=6.0),
                    ]
                    s2[qid] = [0.3, 0.8, 0.1]  # Naive override hurts here!
                snaps.append(
                    QuerySnapshot(
                        qid=qid,
                        domain=dom,
                        query=f"Find value {qid}",
                        gold_pages=frozenset({PageKey(doc_id=doc_id, page_id=gold_pid)}),
                        candidates=tuple(cands),
                    )
                )
    return records, snaps, s2


def test_document_disjoint_split_and_calibration_and_heldout_suite():
    records, snaps, s2 = _make_synthetic_dataset()
    split = build_document_disjoint_split(records, calibration_doc_fraction=0.35, seed=2026)
    manifest = split["manifest"]
    assert manifest["leakage_verified"] is True
    assert manifest["shared_docs"] == 0
    assert manifest["shared_gold_pages"] == 0
    assert manifest["shared_normalized_queries"] == 0

    cal_ids = {r["qid"] for r in split["calibration"]}
    held_ids = {r["qid"] for r in split["heldout_test"]}
    assert not (cal_ids & held_ids)

    snap_by_id = {s.qid: s for s in snaps}
    cal_snaps = [snap_by_id[q] for q in sorted(cal_ids)]
    held_snaps = [snap_by_id[q] for q in sorted(held_ids)]

    cal = calibrate_on_split(cal_snaps, s2, limit=3, target_rerank_cap=0.60)
    suite = evaluate_heldout_suite(
        held_snaps,
        snaps,
        s2,
        frozen_tau=cal["selected_margin_threshold"],
        frozen_w1=cal["selected_stage1_weight"],
        limit=3,
    )
    assert len(suite["policies"]) == 6
    assert set(suite["leave_one_domain_out"].keys()) == {"docvqa", "infovqa", "tabfquad", "arxivqa"}
    # Margin-gated should beat naive override on this mixed-margin synthetic dataset.
    by_name = {p["name"]: p for p in suite["policies"]}
    gated = [p for p in suite["policies"] if p["highlight"]][0]
    naive = by_name["Naive Full Rerank Override (100%)"]
    assert gated["strict_ndcg10"] >= naive["strict_ndcg10"]
    ci = paired_doc_clustered_bootstrap(naive["per_query"], gated["per_query"], n_boot=200, seed=7)
    assert ci["n_queries"] == len(held_snaps)


def test_online_e2e_actually_skips_stage2_when_margin_is_wide():
    s2_calls = []

    def s1_fn(q: str):
        if "wide" in q:
            return [
                PageCandidate(key=PageKey(doc_id="d1", page_id="p1"), stage1_score=20.0),
                PageCandidate(key=PageKey(doc_id="d1", page_id="p2"), stage1_score=10.0),
            ]
        return [
            PageCandidate(key=PageKey(doc_id="d2", page_id="p1"), stage1_score=10.2),
            PageCandidate(key=PageKey(doc_id="d2", page_id="p2"), stage1_score=10.0),
        ]

    def s2_fn(q: str, keys):
        s2_calls.append(q)
        return [0.2, 0.9]

    queries = [
        {"qid": "q1", "domain": "docvqa", "query": "wide confident 1"},
        {"qid": "q2", "domain": "docvqa", "query": "narrow ambiguous 2"},
        {"qid": "q3", "domain": "docvqa", "query": "wide confident 3"},
        {"qid": "q4", "domain": "docvqa", "query": "narrow ambiguous 4"},
    ]
    res = run_online_e2e_benchmark(
        queries,
        stage1_retrieve_fn=s1_fn,
        stage2_rerank_fn=s2_fn,
        config=RoutingConfig(margin_threshold=1.5, fusion_mode="zscore_linear", stage1_weight=0.6),
        policy_name="PageGate",
        warmup_queries=0,
    )
    assert res["measurement_tag"] == "MEASURED"
    assert res["stage2_actual_calls"] == 2
    assert res["actual_rerank_rate"] == 0.5
    assert s2_calls == ["narrow ambiguous 2", "narrow ambiguous 4"]

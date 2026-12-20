"""Unit tests for dispersion-normalized and quantile-normalized margin routing in PageGate-RAG."""

from __future__ import annotations

from pathlib import Path
import pytest

from benchmarks.normalized_lodo_analysis import run_normalized_lodo_audit
from pagegate import (
    MarginGatedRouter,
    PageCandidate,
    QuantileMarginNormalizer,
    RollingQuantileNormalizer,
    RoutingConfig,
    compute_stage1_margin,
    normalize_page_key,
)


def test_slate_dispersion_margin_positive_affine_invariance():
    base_scores = [22.5, 21.0, 18.2, 17.5, 16.0, 15.8, 14.2, 13.9]
    cands_base = [PageCandidate(normalize_page_key("D1", i), s) for i, s in enumerate(base_scores)]
    # Rescale scores s -> 3.5 * s + 120.0 (simulating longer query token sum in ColQwen2 MaxSim)
    cands_scaled = [PageCandidate(normalize_page_key("D1", i), 3.5 * s + 120.0) for i, s in enumerate(base_scores)]

    for mode in ("slate_std", "slate_iqr"):
        m_base = compute_stage1_margin(cands_base, mode=mode, eps=1e-12)
        m_scaled = compute_stage1_margin(cands_scaled, mode=mode, eps=1e-12)
        assert m_base is not None and m_scaled is not None
        assert m_base == pytest.approx(m_scaled, rel=1e-7)

    # Router decision must also be identical across affine domain rescaling
    cfg = RoutingConfig(margin_threshold=0.55, margin_mode="slate_std", fusion_mode="zscore_linear", stage1_weight=0.4)
    router = MarginGatedRouter(cfg)
    d1 = router.route("Q", cands_base, stage2_score_fn=lambda _q, _k: [0.1] * 8)
    d2 = router.route("Q", cands_scaled, stage2_score_fn=lambda _q, _k: [0.1] * 8)
    assert d1.rerank_triggered == d2.rerank_triggered
    assert d1.stage1_margin == pytest.approx(d2.stage1_margin, rel=1e-5)


def test_quantile_and_rolling_normalizers_break_bf16_zero_ties_cleanly():
    # Simulate tabfquad-like 70% exact zero BF16 margins
    ref = [0.0] * 70 + [0.0625] * 15 + [0.125] * 10 + [1.25] * 5
    qn = QuantileMarginNormalizer(ref, seed=2026)
    qs_zero = [qn.transform(0.0, qid=f"q_{i}") for i in range(200)]
    # Zero margins map uniformly across [0, 0.70), so ~20/70 * 70% ~= 20% fall below tau=0.20!
    below_20 = sum(1 for v in qs_zero if v < 0.20) / len(qs_zero)
    assert 0.18 <= below_20 <= 0.38
    assert qn.transform(2.0, qid="q_high") == pytest.approx(1.0)

    rq = RollingQuantileNormalizer(window_size=20, seed=2026)
    stream_vals = [rq.observe_and_transform(0.0, qid=f"s_{i}") for i in range(40)]
    assert all(0.0 < v < 1.0 for v in stream_vals)


def test_normalized_lodo_audit_stabilizes_vidore_domains():
    repo_root = Path(__file__).resolve().parents[1]
    res = run_normalized_lodo_audit(repo_root, figure_out_dir=None)
    assert res["bf16_ulp_quantization_verified"] is True
    raw_range = res["lodo_methods"]["raw_scalar"]["domain_rerank_rate_range_pp"]
    pgq_range = res["lodo_methods"]["tiebroken_empirical_quantile"]["domain_rerank_rate_range_pp"]
    assert raw_range > 90.0
    assert pgq_range < 10.0
    assert res["paired_doc_clustered_bootstrap_95ci"]["pagegate_q_vs_stage1"]["excludes_zero"] is True
    assert res["paired_doc_clustered_bootstrap_95ci"]["pagegate_q_mc200_vs_matched_random_20pct"]["excludes_zero"] is True

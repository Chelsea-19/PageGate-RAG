"""Scale- and Quantile-Normalized Margin LODO Audit & Publication Figure Generator for PageGate-RAG."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import statistics
from typing import Any, Sequence

from pagegate.router import QuantileMarginNormalizer, RollingQuantileNormalizer


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (p / 100.0) * (len(sorted_vals) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo]))


def _doc_clustered_bootstrap(
    doc_ids: list[str],
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    clusters: dict[str, list[float]] = defaultdict(list)
    diffs: list[float] = []
    for doc_id, a, b in zip(doc_ids, vals_a, vals_b):
        d = float(b) - float(a)
        clusters[str(doc_id)].append(d)
        diffs.append(d)
    clist = list(clusters.values())
    rng = random.Random(seed)
    n_cl = len(clist)
    boots: list[float] = []
    for _ in range(n_boot):
        tot = 0.0
        cnt = 0
        for _ in range(n_cl):
            g = clist[rng.randrange(n_cl)]
            tot += sum(g)
            cnt += len(g)
        boots.append(tot / cnt)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "n_queries": len(diffs),
        "n_documents": n_cl,
        "n_boot": n_boot,
        "mean_delta_b_minus_a": round(sum(diffs) / len(diffs), 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "improved_queries": sum(1 for d in diffs if d > 1e-9),
        "regressed_queries": sum(1 for d in diffs if d < -1e-9),
    }


def _select_tau_on_source(
    scores: Sequence[float],
    s1_ndcg: Sequence[float],
    fz_ndcg: Sequence[float],
    *,
    cap: float = 0.45,
    penalty: float = 0.015,
) -> float:
    sorted_sc = sorted(scores)
    taus = sorted({round(_percentile(sorted_sc, p), 6) for p in (20, 25, 30, 35, 40, 45)})
    best: tuple[float, float, float, float] | None = None
    n = len(scores)
    for tau in taus:
        trig_cnt = 0
        nd_sum = 0.0
        for sc, s1, fz in zip(scores, s1_ndcg, fz_ndcg):
            if sc < tau:
                trig_cnt += 1
                nd_sum += fz
            else:
                nd_sum += s1
        rr = trig_cnt / n
        nd = nd_sum / n
        util = nd - penalty * rr
        if rr <= cap + 1e-9:
            cand = (util, nd, -rr, float(tau))
            if best is None or cand[:3] > best[:3]:
                best = cand
    return best[3] if best is not None else float(taus[0])


def run_normalized_lodo_audit(
    repo_root: Path,
    figure_out_dir: Path | None = None,
) -> dict[str, Any]:
    with (repo_root / "results" / "v2" / "per_query_results.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with (repo_root / "results" / "v2" / "latency_breakdown.csv").open("r", encoding="utf-8", newline="") as f:
        lat_rows = list(csv.DictReader(f))
    summary_v2 = json.loads((repo_root / "results" / "v2" / "benchmark_summary.json").read_text(encoding="utf-8"))

    n_total = len(rows)
    qids_all = [str(r["qid"]) for r in rows]
    domains_all = [str(r["domain"]) for r in rows]
    doc_ids = [str(r["doc_id"]) for r in rows]
    margins_all = [float(r["margin"]) for r in rows]
    s1_arr = [float(r["s1_ndcg10"]) for r in rows]
    naive_arr = [float(r["naive_ndcg10"]) for r in rows]
    fz_arr = [float(r["fullz_ndcg10"]) for r in rows]

    # 1. BF16 dyadic grid & domain distribution audit
    bf16_grid_exact = all(abs(m * 16.0 - round(m * 16.0)) <= 1e-6 for m in margins_all)
    dom_indices: dict[str, list[int]] = defaultdict(list)
    for idx, dom in enumerate(domains_all):
        dom_indices[dom].append(idx)
    sorted_domains = sorted(dom_indices.keys())

    domain_margin_stats: dict[str, Any] = {}
    for dom in sorted_domains:
        idxs = dom_indices[dom]
        m = [margins_all[i] for i in idxs]
        m_sorted = sorted(m)
        q25 = _percentile(m_sorted, 25)
        q50 = _percentile(m_sorted, 50)
        q75 = _percentile(m_sorted, 75)
        n_d = len(idxs)
        domain_margin_stats[dom] = {
            "n_queries": n_d,
            "mean_margin": round(statistics.fmean(m), 4),
            "median_margin": round(q50, 4),
            "iqr_margin": round(q75 - q25, 4),
            "std_margin": round(statistics.pstdev(m) if n_d > 1 else 0.0, 4),
            "zero_tie_rate": round(sum(1 for v in m if v == 0.0) / n_d, 4),
            "stage1_ndcg10": round(sum(s1_arr[i] for i in idxs) / n_d, 4),
            "naive_ndcg10": round(sum(naive_arr[i] for i in idxs) / n_d, 4),
            "full_zscore_ndcg10": round(sum(fz_arr[i] for i in idxs) / n_d, 4),
        }

    # 2. Construct normalized margin scores for the 4 LODO methods
    methods = ("raw_scalar", "linear_iqr", "causal_rolling_quantile_w25", "tiebroken_empirical_quantile")
    method_results: dict[str, Any] = {}
    method_per_query_ndcg: dict[str, list[float]] = {}
    method_per_query_trig: dict[str, list[bool]] = {}

    for method in methods:
        scores = [0.0] * n_total
        for dom in sorted_domains:
            idxs = dom_indices[dom]
            m = [margins_all[i] for i in idxs]
            qids = [qids_all[i] for i in idxs]
            if method == "raw_scalar":
                sc = m
            elif method == "linear_iqr":
                m_sorted = sorted(m)
                iqr = _percentile(m_sorted, 75) - _percentile(m_sorted, 25)
                scale = iqr if iqr > 1e-6 else ((statistics.pstdev(m) if len(m) > 1 else 0.0) + 1e-6)
                sc = [val / scale for val in m]
            elif method == "causal_rolling_quantile_w25":
                rq = RollingQuantileNormalizer(window_size=25, prior_margins=(0.0, 0.5, 2.0, 6.0), seed=0)
                sc = [rq.observe_and_transform(val, qid=q) for val, q in zip(m, qids)]
            elif method == "tiebroken_empirical_quantile":
                qn = QuantileMarginNormalizer(m, seed=0)
                sc = [qn.transform(val, qid=q) for val, q in zip(m, qids)]
            else:
                raise ValueError(method)
            for pos, val in zip(idxs, sc):
                scores[pos] = val

        lodo_trig = [False] * n_total
        per_dom_lodo: dict[str, Any] = {}
        for held in sorted_domains:
            tr_idxs = [i for i in range(n_total) if domains_all[i] != held]
            te_idxs = dom_indices[held]
            tau_star = _select_tau_on_source(
                [scores[i] for i in tr_idxs],
                [s1_arr[i] for i in tr_idxs],
                [fz_arr[i] for i in tr_idxs],
            )
            te_nd_list: list[float] = []
            te_trig_cnt = 0
            for i in te_idxs:
                trig = scores[i] < tau_star
                lodo_trig[i] = trig
                if trig:
                    te_trig_cnt += 1
                    te_nd_list.append(fz_arr[i])
                else:
                    te_nd_list.append(s1_arr[i])
            n_te = len(te_idxs)
            te_nd_mean = sum(te_nd_list) / n_te
            s1_te_mean = sum(s1_arr[i] for i in te_idxs) / n_te
            per_dom_lodo[held] = {
                "n_queries": n_te,
                "calibrated_tau": round(tau_star, 4),
                "strict_ndcg10": round(te_nd_mean, 4),
                "rerank_rate": round(te_trig_cnt / n_te, 4),
                "delta_vs_stage1": round(te_nd_mean - s1_te_mean, 4),
            }

        pooled_nd = [fz_arr[i] if lodo_trig[i] else s1_arr[i] for i in range(n_total)]
        rrs = [v["rerank_rate"] for v in per_dom_lodo.values()]
        nds = [v["strict_ndcg10"] for v in per_dom_lodo.values()]
        rerank_cnt = sum(1 for t in lodo_trig if t)
        method_per_query_ndcg[method] = pooled_nd
        method_per_query_trig[method] = lodo_trig
        method_results[method] = {
            "pooled_ndcg10": round(sum(pooled_nd) / n_total, 4),
            "macro_ndcg10": round(sum(nds) / len(nds), 4),
            "pooled_rerank_rate": round(rerank_cnt / n_total, 4),
            "rerank_queries": rerank_cnt,
            "domain_rerank_rate_range_pp": round((max(rrs) - min(rrs)) * 100.0, 2),
            "domain_rerank_rate_std_pp": round(statistics.pstdev(rrs) * 100.0, 2),
            "per_domain": per_dom_lodo,
        }

    # 3. 200-seed Monte Carlo tie-breaking expectation & matched-budget random baseline
    mc_ndcgs: list[float] = []
    mc_rrs: list[float] = []
    mc_ranges: list[float] = []
    mc_q_ndcg = [0.0] * n_total
    for s in range(200):
        scores = [0.0] * n_total
        for dom in sorted_domains:
            idxs = dom_indices[dom]
            m = [margins_all[i] for i in idxs]
            qids = [qids_all[i] for i in idxs]
            qn = QuantileMarginNormalizer(m, seed=2026 + s)
            for pos, val, q in zip(idxs, m, qids):
                scores[pos] = qn.transform(val, qid=q)
        lodo_trig = [False] * n_total
        dom_rrs: list[float] = []
        for held in sorted_domains:
            tr_idxs = [i for i in range(n_total) if domains_all[i] != held]
            te_idxs = dom_indices[held]
            tau_star = _select_tau_on_source(
                [scores[i] for i in tr_idxs],
                [s1_arr[i] for i in tr_idxs],
                [fz_arr[i] for i in tr_idxs],
            )
            te_trig_cnt = 0
            for i in te_idxs:
                trig = scores[i] < tau_star
                lodo_trig[i] = trig
                if trig:
                    te_trig_cnt += 1
            dom_rrs.append(te_trig_cnt / len(te_idxs))
        q_nd_sum = 0.0
        for i in range(n_total):
            val = fz_arr[i] if lodo_trig[i] else s1_arr[i]
            mc_q_ndcg[i] += val / 200.0
            q_nd_sum += val
        mc_ndcgs.append(q_nd_sum / n_total)
        mc_rrs.append(sum(1 for t in lodo_trig if t) / n_total)
        mc_ranges.append((max(dom_rrs) - min(dom_rrs)) * 100.0)

    n_pick_q = int(round((sum(mc_rrs) / len(mc_rrs)) * n_total))
    rng_r = random.Random(2026)
    rand_q_ndcg = [0.0] * n_total
    idx_all = list(range(n_total))
    for _ in range(200):
        chosen = set(rng_r.sample(idx_all, n_pick_q))
        for i in idx_all:
            rand_q_ndcg[i] += (fz_arr[i] if i in chosen else s1_arr[i]) / 200.0

    paired_cis = {
        "pagegate_q_vs_stage1": _doc_clustered_bootstrap(doc_ids, s1_arr, method_per_query_ndcg["tiebroken_empirical_quantile"]),
        "pagegate_q_vs_raw_lodo": _doc_clustered_bootstrap(doc_ids, method_per_query_ndcg["raw_scalar"], method_per_query_ndcg["tiebroken_empirical_quantile"]),
        "pagegate_q_vs_linear_iqr_lodo": _doc_clustered_bootstrap(doc_ids, method_per_query_ndcg["linear_iqr"], method_per_query_ndcg["tiebroken_empirical_quantile"]),
        "pagegate_q_vs_matched_random_20pct": _doc_clustered_bootstrap(doc_ids, rand_q_ndcg, method_per_query_ndcg["tiebroken_empirical_quantile"]),
        "pagegate_q_vs_full_zscore_100pct": _doc_clustered_bootstrap(doc_ids, fz_arr, method_per_query_ndcg["tiebroken_empirical_quantile"]),
        "pagegate_q_mc200_vs_stage1": _doc_clustered_bootstrap(doc_ids, s1_arr, mc_q_ndcg),
        "pagegate_q_mc200_vs_matched_random_20pct": _doc_clustered_bootstrap(doc_ids, rand_q_ndcg, mc_q_ndcg),
        "pagegate_rq_w25_vs_raw_lodo": _doc_clustered_bootstrap(doc_ids, method_per_query_ndcg["raw_scalar"], method_per_query_ndcg["causal_rolling_quantile_w25"]),
    }

    # 4. E2E latency projection on the n=60 measured L4 subset using exact measured per-query stage1/full timings
    s1_e2e: dict[str, float] = {}
    fz_e2e: dict[str, float] = {}
    for lr in lat_rows:
        if lr["policy"] == "ColQwen2 Only (Online E2E)":
            s1_e2e[str(lr["qid"])] = float(lr["total_e2e_ms"])
        elif lr["policy"] == "Full Z-Score Rerank (Online E2E)":
            fz_e2e[str(lr["qid"])] = float(lr["total_e2e_ms"])
    trig_map_q = dict(zip(qids_all, method_per_query_trig["tiebroken_empirical_quantile"]))
    q_e2e_lats = [fz_e2e[q] if trig_map_q[q] else s1_e2e[q] for q in s1_e2e]
    q_e2e_calls = sum(1 for q in s1_e2e if trig_map_q[q])
    q_e2e_sorted = sorted(q_e2e_lats)
    q_e2e_mean = sum(q_e2e_lats) / len(q_e2e_lats)

    mc_ndcgs_sorted = sorted(mc_ndcgs)
    payload = {
        "bf16_ulp_quantization_verified": bf16_grid_exact,
        "bf16_step_size": 0.0625,
        "domain_margin_distributions": domain_margin_stats,
        "lodo_methods": method_results,
        "monte_carlo_200_seed_tiebreak": {
            "mean_ndcg10": round(sum(mc_ndcgs) / len(mc_ndcgs), 4),
            "p05_ndcg10": round(_percentile(mc_ndcgs_sorted, 5), 4),
            "p95_ndcg10": round(_percentile(mc_ndcgs_sorted, 95), 4),
            "mean_rerank_rate": round(sum(mc_rrs) / len(mc_rrs), 4),
            "mean_domain_rr_range_pp": round(sum(mc_ranges) / len(mc_ranges), 2),
            "matched_random_budget_queries": n_pick_q,
            "matched_random_ndcg10": round(sum(rand_q_ndcg) / len(rand_q_ndcg), 4),
        },
        "paired_doc_clustered_bootstrap_95ci": paired_cis,
        "e2e_60q_reconstructed_from_measured_paths": {
            "n_queries": len(q_e2e_lats),
            "stage2_calls": q_e2e_calls,
            "rerank_rate": round(q_e2e_calls / len(q_e2e_lats), 4),
            "mean_ms": round(q_e2e_mean, 2),
            "p50_ms": round(_percentile(q_e2e_sorted, 50), 2),
            "p95_ms": round(_percentile(q_e2e_sorted, 95), 2),
            "speedup_vs_full_rerank_mean_pct": round((1.0 - q_e2e_mean / 2923.90) * 100.0, 1),
            "est_qps": round(1000.0 / q_e2e_mean, 3),
        },
    }

    out_json = repo_root / "results" / "v2" / "normalized_margin_lodo.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    if figure_out_dir is not None:
        figure_out_dir.mkdir(parents=True, exist_ok=True)
        _render_publication_figures(rows, summary_v2, payload, figure_out_dir)

    return payload


def _render_publication_figures(
    rows: list[dict[str, str]],
    summary_v2: dict[str, Any],
    audit: dict[str, Any],
    out_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    df = pd.DataFrame(rows)
    df["margin"] = df["margin"].astype(float)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
    })
    domains = ["arxivqa", "infovqa", "docvqa", "tabfquad"]
    dom_labels = ["ArXivQA\n(n=52)", "InfoVQA\n(n=52)", "DocVQA\n(n=52)", "TabFQuAD\n(n=55)"]
    navy, teal, coral, slate, gold = "#1B365D", "#008080", "#D95F02", "#64748B", "#E6AB02"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    box_data = [df[df["domain"] == d]["margin"].to_numpy() for d in domains]
    bp = ax1.boxplot(box_data, tick_labels=dom_labels, patch_artist=True, widths=0.52, showfliers=True)
    for patch, col in zip(bp["boxes"], [navy, teal, gold, coral]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax1.axhline(0.375, color="#B91C1C", linestyle="--", linewidth=1.2, label="Global frozen $\\tau = 0.375$")
    ax1.set_ylabel("Raw ColQwen2 Top-1$-$Top-2 Margin ($s_1 - s_2$)")
    ax1.set_title("(a) 49$\\times$ Cross-Domain Raw Margin Scale Shift")
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    zero_rates = [audit["domain_margin_distributions"][d]["zero_tie_rate"] * 100.0 for d in domains]
    bars = ax2.bar(dom_labels, zero_rates, color=[navy, teal, gold, coral], alpha=0.82, width=0.52)
    for b, val in zip(bars, zero_rates):
        ax2.text(b.get_x() + b.get_width() / 2.0, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Exact Zero-Margin Tie Rate (%) [BF16 $\\mathrm{ulp}=0.0625$]")
    ax2.set_title("(b) BF16 Quantization Zero-Point Mass")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_bf16_margin_shift.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.6))
    x = np.arange(len(domains))
    w = 0.20
    m_keys = [
        ("raw_scalar", "Raw Scalar $\\tau$", slate),
        ("linear_iqr", "Linear $m/\\mathrm{IQR}$", gold),
        ("causal_rolling_quantile_w25", "PageGate-RQ (Causal $W=25$)", teal),
        ("tiebroken_empirical_quantile", "PageGate-Q (Tie-Broken ECDF)", navy),
    ]
    for idx, (mk, lbl, col) in enumerate(m_keys):
        rrs = [audit["lodo_methods"][mk]["per_domain"][d]["rerank_rate"] * 100.0 for d in domains]
        ax1.bar(x + (idx - 1.5) * w, rrs, width=w, label=lbl, color=col, alpha=0.88)
    ax1.axhline(20.0, color="#0F766E", linestyle=":", linewidth=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Held-Out Domain Rerank Rate (%)")
    ax1.set_title("(a) LODO Trigger Rate Drift (98.2 pp $\\rightarrow$ 1.9 pp)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax1.grid(axis="y", alpha=0.25)

    pol_keys = [
        ("s1", "ColQwen2 Only (0%)", slate),
        ("raw", "Raw Margin LODO (36.5%)", coral),
        ("pgq", "PageGate-Q LODO (19.9%)", navy),
        ("fz", "Full Z-Score (100%)", teal),
    ]
    for idx, (pk, lbl, col) in enumerate(pol_keys):
        if pk == "s1":
            vals = [audit["domain_margin_distributions"][d]["stage1_ndcg10"] for d in domains]
        elif pk == "raw":
            vals = [audit["lodo_methods"]["raw_scalar"]["per_domain"][d]["strict_ndcg10"] for d in domains]
        elif pk == "pgq":
            vals = [audit["lodo_methods"]["tiebroken_empirical_quantile"]["per_domain"][d]["strict_ndcg10"] for d in domains]
        else:
            vals = [audit["domain_margin_distributions"][d]["full_zscore_ndcg10"] for d in domains]
        ax2.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.88)
    ax2.set_xticks(x)
    ax2.set_xticklabels(dom_labels)
    ax2.set_ylim(0.60, 1.02)
    ax2.set_ylabel("Strict nDCG@10")
    ax2.set_title("(b) Held-Out LODO Quality Across ViDoRe Domains")
    ax2.legend(loc="lower left", frameon=True, fontsize=7.8)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_lodo_stabilization.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))
    pareto = summary_v2["pareto_curve_heldout"]
    px = [p["replayed_mean_ms"] for p in pareto]
    py = [p["strict_ndcg"] for p in pareto]
    ax1.plot(px, py, "-o", color=slate, linewidth=1.6, markersize=5, label="Raw-Margin Sweep (Replayed)")
    ax1.scatter([238.8], [0.8218], color=slate, s=65, zorder=5)
    ax1.scatter([1162.5], [0.8239], color=coral, marker="s", s=75, zorder=6, label="PageGate Raw ($\\tau=0.375$, 38.9%)")
    pgq_lat = 238.8 + audit["lodo_methods"]["tiebroken_empirical_quantile"]["pooled_rerank_rate"] * (2974.0 - 238.8)
    ax1.scatter([pgq_lat], [audit["lodo_methods"]["tiebroken_empirical_quantile"]["pooled_ndcg10"]], color=navy, marker="*", s=160, zorder=7, label="PageGate-Q LODO (19.9%, 0.8300)")
    ax1.scatter([2974.0], [0.8264], color=teal, marker="^", s=75, zorder=6, label="Full Z-Score (100%, 0.8264)")
    ax1.scatter([2974.0], [0.8286], color=gold, marker="D", s=65, zorder=6, label="Full RRF (100%, 0.8286)")
    ax1.set_xlabel("Mean Query Latency (ms)")
    ax1.set_ylabel("Held-Out Strict nDCG@10 ($n=211$)")
    ax1.set_title("(a) Quality--Latency Pareto Frontier")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.8)
    ax1.grid(True, alpha=0.25)

    q_e2e = audit["e2e_60q_reconstructed_from_measured_paths"]
    e2e_labels = [
        "ColQwen2\nOnly (0%)",
        f"PageGate-Q\n({q_e2e['rerank_rate']*100:.1f}% E2E*)",
        "PageGate Raw\n(31.7% E2E)",
        "Full Z-Score\n(100% E2E)",
    ]
    means = [241.32, q_e2e["mean_ms"], 915.66, 2923.90]
    p50s = [240.81, q_e2e["p50_ms"], 241.24, 3132.24]
    xb = np.arange(len(e2e_labels))
    ax2.bar(xb - 0.17, means, width=0.32, color=navy, alpha=0.88, label="Warm Mean (ms)")
    ax2.bar(xb + 0.17, p50s, width=0.32, color=teal, alpha=0.82, label="Median P50 (ms)")
    for i, (mv, pv) in enumerate(zip(means, p50s)):
        ax2.text(i - 0.17, mv + 55, f"{mv:.0f}", ha="center", va="bottom", fontsize=8)
        ax2.text(i + 0.17, pv + 55, f"{pv:.0f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(e2e_labels)
    ax2.set_ylim(0, 3550)
    ax2.set_ylabel("NVIDIA L4 Dual-Resident Latency (ms)")
    ax2.set_title("(b) Online End-to-End Latency ($n=60$ L4 BF16)")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_pareto_latency.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    fig_dir = root.parents[1] / "02_pagegate_rag_arxiv" / "figures"
    res = run_normalized_lodo_audit(root, figure_out_dir=fig_dir)
    print(json.dumps(res["paired_doc_clustered_bootstrap_95ci"], indent=2))

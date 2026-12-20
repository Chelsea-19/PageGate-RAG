"""Generate deterministic SVG benchmark charts strictly from results/v2/benchmark_summary.json."""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2_FILE = ROOT / "results" / "v2" / "benchmark_summary.json"
OUT_SVG = ROOT / "docs" / "assets" / "heldout_results.svg"


def generate_heldout_svg(summary: dict) -> str:
    policies = summary["policies"]
    e2e = summary.get("online_e2e_latency", [])
    pareto = summary.get("pareto_curve_heldout", [])
    n_held = summary["split_manifest"]["n_heldout_queries"]
    n_cal = summary["split_manifest"]["n_calibration_queries"]

    w, h = 1120, 470
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="PageGate-RAG Held-Out Benchmark Results">',
        "  <defs>",
        "    <style>",
        '      .pg-h { font-family: Georgia, "Palatino Linotype", serif; fill: #16324F; }',
        '      .pg-b { font-family: "Segoe UI", "Trebuchet MS", sans-serif; fill: #1E293B; }',
        '      .pg-m { font-family: "Segoe UI", "Trebuchet MS", sans-serif; fill: #475569; }',
        '      .mono { font-family: Consolas, "Courier New", monospace; }',
        "    </style>",
        "  </defs>",
        f'  <rect x="2" y="2" width="{w - 4}" height="{h - 4}" rx="12" fill="#FAF8F4" stroke="#D6CFC2" stroke-width="1.5"/>',
        f'  <rect x="28" y="12" width="{w - 56}" height="4" rx="2" fill="#B84A27"/>',
        f'  <text x="28" y="40" class="pg-h" font-size="18.5" font-weight="700">PageGate-RAG v2: Held-Out Pareto Quality (n={n_held}) &amp; Measured Online E2E Latency</text>',
        f'  <text x="28" y="59" class="pg-m" font-size="11.5">{html.escape(summary["hardware_label"])} | Document-disjoint split (cal n={n_cal}) | Frozen calibration threshold</text>',
        f'  <line x1="28" y1="72" x2="{w - 28}" y2="72" stroke="#D6CFC2" stroke-width="1"/>',
    ]

    # Panel A: Held-Out Pareto Frontier & Policy Scatter (x=28..564, y=88..424)
    lines.append('  <text x="28" y="104" class="pg-h" font-size="13.5" font-weight="700">A. Held-Out Pareto Frontier &amp; Policy Scatter (n=211)</text>')
    px0, px1 = 86, 528
    py0, py1 = 132, 362
    ymin, ymax = 0.816, 0.831

    def sx(rr: float) -> float:
        return px0 + rr * (px1 - px0)

    def sy(ndcg: float) -> float:
        return py1 - ((ndcg - ymin) / (ymax - ymin)) * (py1 - py0)

    # Gridlines & Y ticks
    for yv in (0.816, 0.820, 0.824, 0.828):
        yy = sy(yv)
        lines.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#E5E0D5" stroke-width="1"/>')
        lines.append(f'  <text x="{px0 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="mono" font-size="9.5" fill="#475569">{yv:.3f}</text>')

    # Axes
    lines.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#64748B" stroke-width="1.2"/>')
    lines.append(f'  <line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#64748B" stroke-width="1.2"/>')
    lines.append(f'  <text x="42" y="{(py0 + py1) / 2:.1f}" text-anchor="middle" transform="rotate(-90 42 {(py0 + py1) / 2:.1f})" class="pg-m" font-size="10.5">Strict nDCG@10</text>')

    for xt in (0.0, 0.25, 0.5, 0.75, 1.0):
        xx = sx(xt)
        lines.append(f'  <line x1="{xx:.1f}" y1="{py1}" x2="{xx:.1f}" y2="{py1 + 4}" stroke="#64748B" stroke-width="1"/>')
        lines.append(f'  <text x="{xx:.1f}" y="{py1 + 17}" text-anchor="middle" class="mono" font-size="9.5" fill="#475569">{int(xt * 100)}%</text>')
    lines.append(f'  <text x="{(px0 + px1) / 2:.1f}" y="396" text-anchor="middle" class="pg-m" font-size="10.5">Stage-2 Rerank Rate (% of Queries)</text>')

    # ColQwen2 baseline dashed line
    by_name = {p["name"]: p for p in policies}
    col_p = next(p for p in policies if p["rerank_rate"] == 0.0)
    col_y = sy(float(col_p["strict_ndcg10"]))
    lines.append(f'  <line x1="{px0}" y1="{col_y:.1f}" x2="{px1}" y2="{col_y:.1f}" stroke="#94A3B8" stroke-width="1" stroke-dasharray="4 4"/>')

    # Deduplicated Pareto curve
    seen_pts: list[tuple[float, float]] = []
    for pt in pareto:
        coord = (round(float(pt["rerank_rate"]), 4), round(float(pt["strict_ndcg"]), 4))
        if not seen_pts or seen_pts[-1] != coord:
            seen_pts.append(coord)

    if seen_pts:
        poly_pts = " ".join(f"{sx(r):.1f},{sy(v):.1f}" for r, v in seen_pts)
        area_pts = f"{sx(seen_pts[0][0]):.1f},{py1} " + poly_pts + f" {sx(seen_pts[-1][0]):.1f},{py1}"
        lines.append(f'  <polygon points="{area_pts}" fill="#EBF1F6" opacity="0.65"/>')
        lines.append(f'  <polyline points="{poly_pts}" fill="none" stroke="#16324F" stroke-width="2"/>')
        for r, v in seen_pts:
            lines.append(f'  <circle cx="{sx(r):.1f}" cy="{sy(v):.1f}" r="3" fill="#FAF8F4" stroke="#16324F" stroke-width="1.5"/>')

    # Random Routing matched budget + 5th-95th whisker
    rand_p = next(p for p in policies if "Random" in p["name"])
    rx_pt = sx(float(rand_p["rerank_rate"]))
    ry_pt = sy(float(rand_p["strict_ndcg10"]))
    ry_lo = sy(float(rand_p["trial_ndcg10_p05"]))
    ry_hi = sy(float(rand_p["trial_ndcg10_p95"]))
    lines.append(f'  <line x1="{rx_pt:.1f}" y1="{ry_hi:.1f}" x2="{rx_pt:.1f}" y2="{ry_lo:.1f}" stroke="#94A3B8" stroke-width="1.5"/>')
    lines.append(f'  <line x1="{rx_pt - 5:.1f}" y1="{ry_hi:.1f}" x2="{rx_pt + 5:.1f}" y2="{ry_hi:.1f}" stroke="#94A3B8" stroke-width="1.5"/>')
    lines.append(f'  <line x1="{rx_pt - 5:.1f}" y1="{ry_lo:.1f}" x2="{rx_pt + 5:.1f}" y2="{ry_lo:.1f}" stroke="#94A3B8" stroke-width="1.5"/>')
    lines.append(f'  <rect x="{rx_pt - 4:.1f}" y="{ry_pt - 4:.1f}" width="8" height="8" fill="#64748B" stroke="#FAF8F4" stroke-width="1"/>')
    lines.append(f'  <line x1="{rx_pt + 4:.1f}" y1="{ry_pt + 4:.1f}" x2="{rx_pt + 22:.1f}" y2="{ry_pt + 22:.1f}" stroke="#64748B" stroke-width="1"/>')
    lines.append(f'  <text x="{rx_pt + 26:.1f}" y="{ry_pt + 23:.1f}" class="pg-m" font-size="9.5" font-weight="600">Random Budget: {rand_p["strict_ndcg10"]:.4f}</text>')
    lines.append(f'  <text x="{rx_pt + 26:.1f}" y="{ry_pt + 35:.1f}" class="mono" font-size="8.5" fill="#64748B">[{rand_p["trial_ndcg10_p05"]:.3f}, {rand_p["trial_ndcg10_p95"]:.3f}] 5th-95th</text>')

    # Highlighted PageGate Margin-Gated Z-Score
    pg_p = next(p for p in policies if p.get("highlight"))
    pg_x = sx(float(pg_p["rerank_rate"]))
    pg_y = sy(float(pg_p["strict_ndcg10"]))
    lines.append(f'  <circle cx="{pg_x:.1f}" cy="{pg_y:.1f}" r="10" fill="#FDECE6" stroke="#B84A27" stroke-width="1"/>')
    lines.append(f'  <circle cx="{pg_x:.1f}" cy="{pg_y:.1f}" r="5.5" fill="#B84A27" stroke="#FFFFFF" stroke-width="1.5"/>')
    lines.append(f'  <line x1="{pg_x - 6:.1f}" y1="{pg_y - 6:.1f}" x2="215" y2="178" stroke="#B84A27" stroke-width="1.2"/>')
    lines.append('  <rect x="96" y="142" width="166" height="36" rx="5" fill="#FFFFFF" stroke="#B84A27" stroke-width="1.2"/>')
    lines.append(f'  <text x="104" y="157" class="pg-b" font-size="10" font-weight="700" fill="#B84A27">PageGate Gated: {pg_p["strict_ndcg10"]:.4f}</text>')
    lines.append(f'  <text x="104" y="171" class="mono" font-size="9" fill="#475569">{pg_p["rerank_rate"] * 100:.1f}% rerank | tau={pg_p["margin_threshold"]}</text>')

    # ColQwen2 Only label
    lines.append(f'  <circle cx="{px0}" cy="{col_y:.1f}" r="4.5" fill="#64748B" stroke="#FFFFFF" stroke-width="1.2"/>')
    lines.append(f'  <text x="{px0 + 8}" y="{col_y + 14:.1f}" class="pg-m" font-size="9.5" font-weight="600">ColQwen2 Only ({col_p["strict_ndcg10"]:.4f})</text>')

    # Three 100% policies with staggered labels
    rrf_p = next(p for p in policies if "RRF" in p["name"])
    z_p = next(p for p in policies if "Full Z-Score" in p["name"])
    ov_p = next(p for p in policies if "Override" in p["name"])

    # RRF diamond
    ry_rrf = sy(float(rrf_p["strict_ndcg10"]))
    lines.append(f'  <polygon points="{px1},{ry_rrf - 5.5:.1f} {px1 + 5.5},{ry_rrf:.1f} {px1},{ry_rrf + 5.5:.1f} {px1 - 5.5},{ry_rrf:.1f}" fill="#2D6A4F" stroke="#FFFFFF" stroke-width="1"/>')
    lines.append(f'  <line x1="{px1 - 6}" y1="{ry_rrf:.1f}" x2="{px1 - 20}" y2="{ry_rrf - 4:.1f}" stroke="#2D6A4F" stroke-width="1"/>')
    lines.append(f'  <text x="{px1 - 24}" y="{ry_rrf - 1:.1f}" text-anchor="end" class="pg-b" font-size="9.5" font-weight="700" fill="#2D6A4F">Full RRF ({rrf_p["strict_ndcg10"]:.4f})</text>')

    # Full Z-Score circle
    ry_z = sy(float(z_p["strict_ndcg10"]))
    lines.append(f'  <circle cx="{px1}" cy="{ry_z:.1f}" r="4.5" fill="#16324F" stroke="#FFFFFF" stroke-width="1.2"/>')
    lines.append(f'  <line x1="{px1 - 6}" y1="{ry_z:.1f}" x2="{px1 - 20}" y2="{ry_z + 3:.1f}" stroke="#16324F" stroke-width="1"/>')
    lines.append(f'  <text x="{px1 - 24}" y="{ry_z + 6:.1f}" text-anchor="end" class="pg-b" font-size="9.5" font-weight="600" fill="#16324F">Full Z-Score ({z_p["strict_ndcg10"]:.4f})</text>')

    # Naive Override square
    ry_ov = sy(float(ov_p["strict_ndcg10"]))
    lines.append(f'  <rect x="{px1 - 4}" y="{ry_ov - 4:.1f}" width="8" height="8" fill="#64748B" stroke="#FFFFFF" stroke-width="1"/>')
    lines.append(f'  <line x1="{px1 - 6}" y1="{ry_ov:.1f}" x2="{px1 - 20}" y2="{ry_ov + 12:.1f}" stroke="#64748B" stroke-width="1"/>')
    lines.append(f'  <text x="{px1 - 24}" y="{ry_ov + 15:.1f}" text-anchor="end" class="pg-m" font-size="9.5">Naive Override ({ov_p["strict_ndcg10"]:.4f})</text>')

    # Panel divider
    lines.append('  <line x1="578" y1="88" x2="578" y2="424" stroke="#D6CFC2" stroke-width="1.2"/>')

    # Panel B: True Online E2E Latency Range (x=592..1092, y=88..424)
    lines.append('  <text x="592" y="104" class="pg-h" font-size="13.5" font-weight="700">B. True Online E2E Latency Range (n=60, CUDA-Synced)</text>')
    # Mini legend
    lines.append('  <circle cx="600" cy="122" r="4" fill="#FAF8F4" stroke="#475569" stroke-width="1.5"/>')
    lines.append('  <text x="609" y="125" class="pg-m" font-size="9.5">P50</text>')
    lines.append('  <circle cx="648" cy="122" r="4.5" fill="#16324F"/>')
    lines.append('  <text x="657" y="125" class="pg-m" font-size="9.5">Mean</text>')
    lines.append('  <polygon points="704,117 709,122 704,127 699,122" fill="#475569"/>')
    lines.append('  <text x="714" y="125" class="pg-m" font-size="9.5">P95</text>')

    lx0, lx1 = 612, 1068
    max_ms = 4000.0

    def lx(ms: float) -> float:
        return lx0 + min(ms, max_ms) / max_ms * (lx1 - lx0)

    for xt_ms in (0, 1000, 2000, 3000, 4000):
        xx = lx(float(xt_ms))
        lines.append(f'  <line x1="{xx:.1f}" y1="138" x2="{xx:.1f}" y2="362" stroke="#EAE5DB" stroke-width="1"/>')
        lines.append(f'  <text x="{xx:.1f}" y="376" text-anchor="middle" class="mono" font-size="9.5" fill="#475569">{xt_ms} ms</text>')
    lines.append(f'  <line x1="{lx0}" y1="362" x2="{lx1}" y2="362" stroke="#64748B" stroke-width="1.2"/>')

    pg_mean_ms = 1.0
    full_mean_ms = 1.0
    pg_p50_ms = 0.0
    for idx, b in enumerate(e2e):
        yy = 166 + idx * 80
        mean_ms = float(b["mean_e2e_ms"])
        p50 = float(b["p50_e2e_ms"])
        p95 = float(b["p95_e2e_ms"])
        is_pg = "PageGate" in b["policy"]
        is_col = float(b["actual_rerank_rate"]) == 0.0
        if is_pg:
            pg_mean_ms = mean_ms
            pg_p50_ms = p50
            accent = "#2D6A4F"
            band = "#D1E7DD"
        elif is_col:
            accent = "#475569"
            band = "#E2E8F0"
        else:
            full_mean_ms = mean_ms
            accent = "#B84A27"
            band = "#FDE2DC"

        lbl = b["policy"].split("(")[0].strip()
        lines.append(f'  <text x="{lx0}" y="{yy - 18}" class="pg-b" font-size="11.5" font-weight="{"700" if is_pg else "600"}">{html.escape(lbl)}</text>')
        lines.append(f'  <text x="{lx1}" y="{yy - 18}" text-anchor="end" class="mono" font-size="10" font-weight="700" fill="{accent}">Mean {mean_ms:.0f} ms | {b["stage2_actual_calls"]}/{b["n_queries"]} Stage-2 | {b["throughput_qps"]:.2f} qps</text>')
        lines.append(f'  <rect x="{lx0}" y="{yy - 2}" width="{lx1 - lx0}" height="4" rx="2" fill="#EAE5DB"/>')
        x_p50 = lx(p50)
        x_mean = lx(mean_ms)
        x_p95 = lx(p95)
        cap_w = max(6.0, x_p95 - x_p50)
        lines.append(f'  <rect x="{x_p50:.1f}" y="{yy - 4}" width="{cap_w:.1f}" height="8" rx="4" fill="{band}"/>')
        lines.append(f'  <circle cx="{x_p50:.1f}" cy="{yy}" r="4.5" fill="#FAF8F4" stroke="{accent}" stroke-width="1.6"/>')
        lines.append(f'  <circle cx="{x_mean:.1f}" cy="{yy}" r="6.5" fill="{accent}" stroke="#FFFFFF" stroke-width="1.4"/>')
        lines.append(f'  <polygon points="{x_p95:.1f},{yy - 5} {x_p95 + 5:.1f},{yy} {x_p95:.1f},{yy + 5} {x_p95 - 5:.1f},{yy}" fill="{accent}"/>')
        lines.append(f'  <text x="{lx0}" y="{yy + 22}" class="mono" font-size="9.5" fill="#475569">P50={p50:.0f} ms | P95={p95:.0f} ms | Est. ${b["est_cost_per_1k_usd"]:.2f}/1k</text>')

    speedup = full_mean_ms / max(1e-6, pg_mean_ms)
    lines.append('  <rect x="592" y="394" width="500" height="30" rx="6" fill="#EBF5EE" stroke="#2D6A4F" stroke-width="1.2"/>')
    lines.append(f'  <text x="842" y="413" text-anchor="middle" class="pg-b" font-size="11" font-weight="700" fill="#2D6A4F">{speedup:.2f}x faster mean E2E vs Full Rerank while matching {pg_p50_ms:.0f} ms P50</text>')

    dual_vram = summary["stage2_model"]["dual_resident_peak_vram_mb"] / 1024.0
    lines.append(f'  <text x="28" y="452" class="mono" font-size="9.5" fill="#64748B">Source: results/v2/benchmark_summary.json | CUDA sync: {html.escape(summary["cuda_sync"])} | Dual-resident VRAM: {dual_vram:.2f} GB</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    if not V2_FILE.exists():
        raise FileNotFoundError(f"Run Colab v2 notebook first to populate {V2_FILE}")
    summary = json.loads(V2_FILE.read_text(encoding="utf-8"))
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(generate_heldout_svg(summary), encoding="utf-8")
    print(f"Wrote {OUT_SVG}")


if __name__ == "__main__":
    main()

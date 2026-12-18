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
    n_held = summary["split_manifest"]["n_heldout_queries"]
    n_cal = summary["split_manifest"]["n_calibration_queries"]

    w, h = 920, 410
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="PageGate-RAG Held-Out Benchmark Results">',
        f'  <rect width="{w}" height="{h}" rx="12" fill="#0f172a" stroke="#1e293b" stroke-width="1.5"/>',
        f'  <text x="26" y="34" fill="#f8fafc" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif" font-size="16" font-weight="700">PageGate-RAG v2 · Held-Out Quality (n={n_held}, cal n={n_cal}) &amp; Online E2E Latency</text>',
        f'  <text x="26" y="54" fill="#94a3b8" font-family="sans-serif" font-size="11.5">{html.escape(summary["hardware_label"])} · Document-disjoint split · Frozen calibration threshold</text>',
    ]

    # Left panel: Strict nDCG@10 horizontal bars across all 6 policies
    lines.append('  <text x="26" y="88" fill="#cbd5e1" font-family="sans-serif" font-size="13" font-weight="600">Held-Out Strict nDCG@10 (6 Baselines)</text>')
    y0 = 104
    bar_x = 250
    bar_max_w = 220
    vals = [float(p["strict_ndcg10"]) for p in policies]
    vmin = max(0.0, min(vals) - 0.08)
    vmax = min(1.0, max(vals) + 0.02)

    for idx, p in enumerate(policies):
        y = y0 + idx * 44
        val = float(p["strict_ndcg10"])
        rr = float(p["rerank_rate"]) * 100.0
        bw = max(8.0, (val - vmin) / max(1e-6, vmax - vmin) * bar_max_w)
        fill = "#38bdf8" if p.get("highlight") else ("#64748b" if rr == 0 else "#475569")
        short_name = p["name"].split("(")[0].strip()
        if len(short_name) > 30:
            short_name = short_name[:29] + "…"
        lines.append(f'  <text x="26" y="{y + 16}" fill="#e2e8f0" font-family="sans-serif" font-size="11.5" font-weight="{"700" if p.get("highlight") else "400"}">{html.escape(short_name)}</text>')
        lines.append(f'  <text x="26" y="{y + 30}" fill="#94a3b8" font-family="monospace" font-size="10">rerank={rr:.1f}%</text>')
        lines.append(f'  <rect x="{bar_x}" y="{y + 4}" width="{bar_max_w}" height="18" rx="4" fill="#1e293b"/>')
        lines.append(f'  <rect x="{bar_x}" y="{y + 4}" width="{bw:.1f}" height="18" rx="4" fill="{fill}"/>')
        lines.append(f'  <text x="{bar_x + bar_max_w + 8}" y="{y + 17}" fill="{"#38bdf8" if p.get("highlight") else "#f8fafc"}" font-family="monospace" font-size="11.5" font-weight="700">{val:.4f}</text>')

    # Right panel: True Online E2E Latency (MEASURED)
    rx = 550
    lines.append(f'  <line x1="{rx - 20}" y1="74" x2="{rx - 20}" y2="386" stroke="#1e293b" stroke-width="1.5"/>')
    lines.append(f'  <text x="{rx}" y="88" fill="#cbd5e1" font-family="sans-serif" font-size="13" font-weight="600">True Online E2E Latency (MEASURED)</text>')
    if e2e:
        max_ms = max(float(b["mean_e2e_ms"]) for b in e2e) or 1.0
        for idx, b in enumerate(e2e):
            y = 116 + idx * 82
            mean_ms = float(b["mean_e2e_ms"])
            p50 = float(b["p50_e2e_ms"])
            p95 = float(b["p95_e2e_ms"])
            bw = max(8.0, (mean_ms / max_ms) * 280.0)
            is_pg = "PageGate" in b["policy"]
            fill = "#34d399" if is_pg else ("#64748b" if b["actual_rerank_rate"] == 0 else "#f87171")
            lbl = b["policy"].split("(")[0].strip()
            lines.append(f'  <text x="{rx}" y="{y}" fill="#e2e8f0" font-family="sans-serif" font-size="12" font-weight="{"700" if is_pg else "500"}">{html.escape(lbl)}</text>')
            lines.append(f'  <rect x="{rx}" y="{y + 8}" width="280" height="20" rx="4" fill="#1e293b"/>')
            lines.append(f'  <rect x="{rx}" y="{y + 8}" width="{bw:.1f}" height="20" rx="4" fill="{fill}"/>')
            lines.append(f'  <text x="{rx + 288}" y="{y + 22}" fill="#f8fafc" font-family="monospace" font-size="11.5" font-weight="700">{mean_ms:.0f} ms</text>')
            lines.append(f'  <text x="{rx}" y="{y + 44}" fill="#94a3b8" font-family="monospace" font-size="10">P50={p50:.0f}ms · P95={p95:.0f}ms · calls={b["stage2_actual_calls"]}/{b["n_queries"]} · {b["throughput_qps"]:.2f} qps</text>')
    lines.append(f'  <text x="26" y="{h - 14}" fill="#64748b" font-family="monospace" font-size="10">Generated deterministically from results/v2/benchmark_summary.json · CUDA sync: torch.cuda.synchronize()</text>')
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

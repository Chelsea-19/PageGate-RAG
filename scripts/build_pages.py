"""Build the static GitHub Pages interactive Pareto & Domain Audit dashboard from results/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_FILE = ROOT / "results" / "pareto_benchmark.json"
OUT_DIR = ROOT / "build" / "site"

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>PageGate-RAG · Adaptive Visual RAG Pareto &amp; Domain Explorer</title>
  <style>
    :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#3fb950; --orange:#d29922; --red:#f85149; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); line-height:1.5; }
    header { padding:24px 28px; border-bottom:1px solid var(--border); background:#11161d; }
    header h1 { margin:0 0 6px; font-size:24px; }
    header p { margin:0; color:var(--muted); max-width:920px; }
    main { max-width:1180px; margin:0 auto; padding:24px 20px 60px; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:22px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:20px; }
    .metric { font-size:26px; font-weight:700; color:var(--accent); }
    .label { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
    table { width:100%; border-collapse:collapse; font-size:14px; }
    th, td { text-align:left; padding:10px 12px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-weight:600; }
    .pos { color:var(--green); font-weight:600; }
    .neg { color:var(--red); font-weight:600; }
    svg { width:100%; height:auto; background:#090c10; border:1px solid var(--border); border-radius:8px; }
  </style>
</head>
<body>
  <header>
    <h1>PageGate-RAG · Margin-Gated Multimodal RAG Pareto Explorer</h1>
    <p>Real NVIDIA L4 GPU comparison on a frozen multi-domain visual document pool. Compares Pure Stage-1 ColQwen2, Naive Full Override Reranking, Calibrated Full Fusion, and Margin-Gated Adaptive Routing.</p>
  </header>
  <main>
    <div id="kpis" class="grid"></div>
    <div class="card">
      <h2 style="margin-top:0;">Policy Comparison (Frozen Candidate Pool)</h2>
      <div style="overflow-x:auto;"><table id="policyTable"></table></div>
    </div>
    <div class="card">
      <h2 style="margin-top:0;">Pareto Frontier: Strict nDCG@10 vs Rerank Compute Rate</h2>
      <svg id="paretoSvg" viewBox="0 0 840 340"></svg>
    </div>
    <div class="card">
      <h2 style="margin-top:0;">Domain-Stratified Regression Audit</h2>
      <div style="overflow-x:auto;"><table id="domainTable"></table></div>
    </div>
  </main>
  <script src="data.js"></script>
  <script>
    const d = window.PAGEGATE_DATA;
    const best = d.policies.find(p => p.highlight) || d.policies[0];
    document.getElementById('kpis').innerHTML = [
      ['Corpus Pool', d.corpus_label],
      ['Hardware', d.hardware_label],
      ['Best Strict nDCG@10', best.strict_ndcg10.toFixed(4)],
      ['Rerank Compute Saved', ((1 - best.rerank_rate) * 100).toFixed(0) + '%'],
    ].map(([l,v]) => `<div class="card" style="margin:0"><div class="label">${l}</div><div class="metric">${v}</div></div>`).join('');

    document.getElementById('policyTable').innerHTML =
      `<thead><tr><th>Policy</th><th>Rerank Rate</th><th>Strict nDCG@1</th><th>Strict nDCG@10</th><th>Macro Recall@10</th><th>MRR@10</th><th>Mean Latency (ms)</th><th>P95 Latency (ms)</th></tr></thead><tbody>` +
      d.policies.map(p => `<tr${p.highlight?' style="background:rgba(88,166,255,.08)"':''}><td><strong>${p.name}</strong></td><td>${(p.rerank_rate*100).toFixed(0)}%</td><td>${p.strict_ndcg1.toFixed(4)}</td><td><strong>${p.strict_ndcg10.toFixed(4)}</strong></td><td>${p.macro_recall10.toFixed(4)}</td><td>${p.mrr10.toFixed(4)}</td><td>${p.latency_mean_ms}</td><td>${p.latency_p95_ms}</td></tr>`).join('') +
      `</tbody>`;

    // Plot Pareto SVG
    const pts = d.pareto_curve;
    const ys = pts.map(p => p.strict_ndcg);
    const minY = Math.max(0, Math.min(...ys) - 0.03), maxY = Math.min(1.0, Math.max(...ys) + 0.02);
    const padL = 70, padR = 30, padT = 25, padB = 45, W = 840, H = 340;
    const mapX = r => padL + r * (W - padL - padR);
    const mapY = y => padT + (maxY - y) / Math.max(1e-6, maxY - minY) * (H - padT - padB);
    let svg = `<line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="#30363d"/><line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H-padB}" stroke="#30363d"/>`;
    for (let i=0;i<=4;i++){
      const r = i*0.25, x = mapX(r);
      svg += `<text x="${x}" y="${H-20}" fill="#8b949e" font-size="11" text-anchor="middle">${Math.round(r*100)}%</text>`;
      const yv = minY + (maxY-minY)*(i/4), y = mapY(yv);
      svg += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#1c222b"/><text x="${padL-8}" y="${y+4}" fill="#8b949e" font-size="11" text-anchor="end">${yv.toFixed(3)}</text>`;
    }
    const poly = pts.map(p => `${mapX(p.rerank_rate).toFixed(1)},${mapY(p.strict_ndcg).toFixed(1)}`).join(' ');
    svg += `<polyline fill="none" stroke="#58a6ff" stroke-width="2.5" points="${poly}"/>`;
    pts.forEach(p => {
      const cx = mapX(p.rerank_rate), cy = mapY(p.strict_ndcg);
      svg += `<circle cx="${cx}" cy="${cy}" r="5" fill="#3fb950" stroke="#0d1117" stroke-width="1.5"><title>tau=${p.margin_threshold} | rerank=${(p.rerank_rate*100).toFixed(0)}% | nDCG@10=${p.strict_ndcg}</title></circle>`;
    });
    svg += `<text x="${(padL+W-padR)/2}" y="${H-4}" fill="#8b949e" font-size="12" text-anchor="middle">Stage-2 Rerank Rate (% of Queries)</text>`;
    document.getElementById('paretoSvg').innerHTML = svg;

    // Domain table
    const doms = d.domain_audit;
    document.getElementById('domainTable').innerHTML =
      `<thead><tr><th>Domain</th><th>n</th><th>Stage-1 ColQwen2 nDCG@10</th><th>Naive Override nDCG@10</th><th>Gated Fusion nDCG@10</th><th>Gated vs Stage-1</th><th>Gated Rerank Rate</th></tr></thead><tbody>` +
      Object.entries(doms).map(([dom, m]) => {
        const delta = m.gated_ndcg - m.stage1_ndcg;
        return `<tr><td><strong>${dom}</strong></td><td>${m.n}</td><td>${m.stage1_ndcg.toFixed(4)}</td><td>${m.naive_ndcg.toFixed(4)}</td><td><strong>${m.gated_ndcg.toFixed(4)}</strong></td><td class="${delta>=0?'pos':'neg'}">${delta>=0?'+':''}${delta.toFixed(4)}</td><td>${(m.gated_rerank_rate*100).toFixed(0)}%</td></tr>`;
      }).join('') + `</tbody>`;
  </script>
</body>
</html>
"""


def build_site() -> None:
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Missing {RESULTS_FILE}")
    data = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "index.html").write_text(HTML_TEMPLATE, encoding="utf-8")
    (OUT_DIR / "data.js").write_text(
        "window.PAGEGATE_DATA = " + json.dumps(data, separators=(",", ":"), ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    (OUT_DIR / "pareto_benchmark.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built PageGate-RAG Pages site in {OUT_DIR}")


if __name__ == "__main__":
    build_site()

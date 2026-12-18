"""Build the interactive PageGate-RAG GitHub Pages dashboard (Pilot vs Held-Out v2, Domain, Latency Mode)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT_FILE = ROOT / "results" / "pareto_benchmark.json"
V2_FILE = ROOT / "results" / "v2" / "benchmark_summary.json"
OUT_DIR = ROOT / "build" / "site"

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>PageGate-RAG · Held-Out Pareto, LODO &amp; Online E2E Latency Explorer</title>
  <style>
    :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#3fb950; --orange:#d29922; --red:#f85149; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); line-height:1.5; }
    header { padding:24px 28px; border-bottom:1px solid var(--border); background:#11161d; }
    header h1 { margin:0 0 6px; font-size:24px; }
    header p { margin:0; color:var(--muted); max-width:940px; font-size:14px; }
    main { max-width:1180px; margin:0 auto; padding:22px 20px 60px; }
    .controls { display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:20px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
    .controls label { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; margin-right:4px; }
    button.tab, select { background:#0d1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 12px; font-size:13px; cursor:pointer; }
    button.tab.active { border-color:var(--accent); color:var(--accent); background:rgba(88,166,255,.12); font-weight:600; }
    .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; font-family:monospace; }
    .badge.measured { background:rgba(63,185,80,.15); color:var(--green); border:1px solid rgba(63,185,80,.4); }
    .badge.replayed { background:rgba(210,153,34,.15); color:var(--orange); border:1px solid rgba(210,153,34,.4); }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:20px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; margin-bottom:20px; }
    .metric { font-size:24px; font-weight:700; color:var(--accent); }
    .label { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
    .note { font-size:13px; color:var(--muted); margin:6px 0 0; }
    table { width:100%; border-collapse:collapse; font-size:13.5px; }
    th, td { text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-weight:600; white-space:nowrap; }
    .pos { color:var(--green); font-weight:600; }
    .neg { color:var(--red); font-weight:600; }
    svg { width:100%; height:auto; background:#090c10; border:1px solid var(--border); border-radius:8px; }
    @media (max-width:640px) { header { padding:18px 16px; } main { padding:16px 12px 48px; } table { font-size:12px; } }
  </style>
</head>
<body>
  <header>
    <h1>PageGate-RAG · Adaptive Visual RAG Benchmark Explorer</h1>
    <p>Switch between the hardened document-disjoint <strong>Held-Out v2</strong> benchmark (calibration-frozen threshold, LODO, matched-budget random baseline, true online CUDA-synced E2E latency) and the <strong>Historical Pilot (n=80)</strong>.</p>
  </header>
  <main>
    <div class="controls">
      <label>Dataset:</label>
      <button id="btnV2" class="tab active" onclick="setMode('v2')">Held-Out Benchmark v2</button>
      <button id="btnPilot" class="tab" onclick="setMode('pilot')">Historical Pilot (n=80)</button>
      <label style="margin-left:10px;">Domain:</label>
      <select id="domSelect" onchange="render()"><option value="all">All Domains</option></select>
      <label style="margin-left:10px;">Latency View:</label>
      <select id="latSelect" onchange="render()">
        <option value="measured">True Online E2E (MEASURED)</option>
        <option value="replayed">Component-Timing Replay (REPLAYED)</option>
      </select>
    </div>
    <div id="kpis" class="grid"></div>
    <div class="card">
      <h2 id="polTitle" style="margin-top:0;">Policy Comparison</h2>
      <div style="overflow-x:auto;"><table id="policyTable"></table></div>
      <p id="polNote" class="note"></p>
    </div>
    <div class="card" id="e2eCard">
      <h2 style="margin-top:0;">Latency Measurement <span id="latBadge" class="badge measured">MEASURED</span></h2>
      <div style="overflow-x:auto;"><table id="e2eTable"></table></div>
      <p id="e2eNote" class="note"></p>
    </div>
    <div class="card">
      <h2 style="margin-top:0;">Pareto Frontier: Strict nDCG@10 vs Stage-2 Rerank Rate</h2>
      <svg id="paretoSvg" viewBox="0 0 840 330"></svg>
    </div>
    <div class="card" id="ciCard">
      <h2 style="margin-top:0;">Document-Clustered Paired Bootstrap 95% CIs &amp; Leave-One-Domain-Out (LODO)</h2>
      <div style="overflow-x:auto;"><table id="ciTable"></table></div>
      <div style="overflow-x:auto; margin-top:16px;"><table id="lodoTable"></table></div>
    </div>
    <div class="card">
      <h2 style="margin-top:0;">Domain-Stratified Audit</h2>
      <div style="overflow-x:auto;"><table id="domainTable"></table></div>
    </div>
  </main>
  <script src="data.js"></script>
  <script>
    const D = window.PAGEGATE_DATA;
    let MODE = D.v2 ? 'v2' : 'pilot';
    if (!D.v2) { document.getElementById('btnV2').style.display = 'none'; }

    function setMode(m) {
      MODE = m;
      document.getElementById('btnV2').classList.toggle('active', m === 'v2');
      document.getElementById('btnPilot').classList.toggle('active', m === 'pilot');
      populateDomains();
      render();
    }

    function populateDomains() {
      const sel = document.getElementById('domSelect');
      const doms = MODE === 'v2'
        ? Object.keys(D.v2.policies[0].per_domain || {})
        : Object.keys(D.pilot.domain_audit || {});
      sel.innerHTML = '<option value="all">All Domains</option>' + doms.map(d => `<option value="${d}">${d}</option>`).join('');
    }

    function drawPareto(pts) {
      const ys = pts.map(p => p.strict_ndcg);
      const minY = Math.max(0, Math.min(...ys) - 0.03), maxY = Math.min(1.0, Math.max(...ys) + 0.02);
      const padL = 70, padR = 30, padT = 24, padB = 45, W = 840, H = 330;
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
        svg += `<circle cx="${cx}" cy="${cy}" r="5" fill="#3fb950" stroke="#0d1117" stroke-width="1.5"><title>tau=${p.margin_threshold} | rerank=${(p.rerank_rate*100).toFixed(1)}% | nDCG@10=${p.strict_ndcg}</title></circle>`;
      });
      svg += `<text x="${(padL+W-padR)/2}" y="${H-4}" fill="#8b949e" font-size="12" text-anchor="middle">Stage-2 Rerank Rate (% of Queries)</text>`;
      document.getElementById('paretoSvg').innerHTML = svg;
    }

    function render() {
      const domFilter = document.getElementById('domSelect').value;
      const latMode = document.getElementById('latSelect').value;

      if (MODE === 'v2' && D.v2) {
        const v = D.v2;
        const gated = v.policies.find(p => p.highlight) || v.policies[0];
        const e2eGated = (v.online_e2e_latency || []).find(b => b.policy.includes('PageGate'));
        const e2eFull = (v.online_e2e_latency || []).find(b => b.policy.includes('Full'));
        const e2eSave = (e2eGated && e2eFull) ? ((1 - e2eGated.mean_e2e_ms / e2eFull.mean_e2e_ms) * 100).toFixed(1) + '%' : 'N/A';

        document.getElementById('kpis').innerHTML = [
          ['Held-Out Split', `${v.split_manifest.n_heldout_queries} test / ${v.split_manifest.n_calibration_queries} cal`],
          ['Hardware', v.hardware_label],
          ['Held-Out nDCG@10 (Gated)', gated.strict_ndcg10.toFixed(4)],
          ['Online E2E Latency Saved', `${e2eSave} (MEASURED)`],
        ].map(([l,val]) => `<div class="card" style="margin:0"><div class="label">${l}</div><div class="metric">${val}</div></div>`).join('');

        document.getElementById('polTitle').textContent = `Held-Out Policy Comparison (n=${v.split_manifest.n_heldout_queries}, zero doc/page/query overlap)`;
        document.getElementById('policyTable').innerHTML =
          `<thead><tr><th>Policy</th><th>Rerank Rate</th><th>nDCG@1</th><th>nDCG@5</th><th>nDCG@10</th><th>Recall@10</th><th>MRR@10</th><th>Replayed Mean (ms)</th></tr></thead><tbody>` +
          v.policies.map(p => {
            const dRow = (domFilter !== 'all' && p.per_domain && p.per_domain[domFilter]) ? p.per_domain[domFilter] : null;
            const rr = dRow ? dRow.rerank_rate : p.rerank_rate;
            const nd10 = dRow ? dRow.strict_ndcg10 : p.strict_ndcg10;
            const rec10 = dRow ? dRow.recall10 : p.recall10;
            const mrr10 = dRow ? dRow.mrr10 : p.mrr10;
            return `<tr${p.highlight?' style="background:rgba(88,166,255,.08)"':''}><td><strong>${p.name}</strong></td><td>${(rr*100).toFixed(1)}%</td><td>${dRow?'-':p.strict_ndcg1.toFixed(4)}</td><td>${dRow?'-':p.strict_ndcg5.toFixed(4)}</td><td><strong>${nd10.toFixed(4)}</strong></td><td>${rec10.toFixed(4)}</td><td>${mrr10.toFixed(4)}</td><td>${p.replayed_latency_mean_ms}</td></tr>`;
          }).join('') + `</tbody>`;
        document.getElementById('polNote').textContent = `Frozen parameters selected strictly on calibration split (n=${v.split_manifest.n_calibration_queries}): tau=${v.calibration_selected.tau}, w1=${v.calibration_selected.w1}. Candidate Recall@${v.rerank_limit} = ${(v.policies[0].candidate_recall*100).toFixed(1)}%.`;

        document.getElementById('e2eCard').style.display = 'block';
        const badge = document.getElementById('latBadge');
        if (latMode === 'measured') {
          badge.className = 'badge measured'; badge.textContent = 'MEASURED (ONLINE E2E)';
          document.getElementById('e2eTable').innerHTML =
            `<thead><tr><th>Online Policy</th><th>Actual Stage-2 Calls</th><th>Cold Start (ms)</th><th>Warm Mean (ms)</th><th>P50 (ms)</th><th>P95 (ms)</th><th>P99 (ms)</th><th>Throughput (qps)</th><th>Est. $/1k Queries</th></tr></thead><tbody>` +
            (v.online_e2e_latency || []).map(b => `<tr${b.policy.includes('PageGate')?' style="background:rgba(63,185,80,.08)"':''}><td><strong>${b.policy}</strong></td><td>${b.stage2_actual_calls}/${b.n_queries} (${(b.actual_rerank_rate*100).toFixed(1)}%)</td><td>${b.cold_start_ms}</td><td><strong>${b.mean_e2e_ms}</strong></td><td>${b.p50_e2e_ms}</td><td>${b.p95_e2e_ms}</td><td>${b.p99_e2e_ms}</td><td>${b.throughput_qps}</td><td>$${b.est_cost_per_1k_usd.toFixed(4)}</td></tr>`).join('') + `</tbody>`;
          document.getElementById('e2eNote').textContent = `Both ColQwen2 and Qwen3-VL-Reranker-2B resident on GPU (peak allocated VRAM: ${v.stage2_model.dual_resident_peak_vram_mb} MB), synchronized via ${v.cuda_sync}. Cost is ESTIMATED from measured GPU wall time at $0.70/hr L4 reference rate.`;
        } else {
          badge.className = 'badge replayed'; badge.textContent = 'REPLAYED (COMPONENT TIMING)';
          document.getElementById('e2eTable').innerHTML =
            `<thead><tr><th>Policy</th><th>Rerank Rate</th><th>Replayed Mean (ms)</th><th>Replayed P50 (ms)</th><th>Replayed P95 (ms)</th><th>Replayed P99 (ms)</th></tr></thead><tbody>` +
            v.policies.map(p => `<tr><td><strong>${p.name}</strong></td><td>${(p.rerank_rate*100).toFixed(1)}%</td><td>${p.replayed_latency_mean_ms}</td><td>${p.replayed_latency_p50_ms ?? '-'}</td><td>${p.replayed_latency_p95_ms ?? '-'}</td><td>${p.replayed_latency_p99_ms ?? '-'}</td></tr>`).join('') + `</tbody>`;
          document.getElementById('e2eNote').textContent = 'Component-timing replay sums per-query Stage-1 latency + Stage-2 latency across the frozen held-out test split (REPLAYED, not online E2E).';
        }

        drawPareto(v.pareto_curve_heldout || []);

        document.getElementById('ciCard').style.display = 'block';
        document.getElementById('ciTable').innerHTML =
          `<thead><tr><th>Paired Comparison (B − A)</th><th>Queries / Docs</th><th>Mean Δ nDCG@10</th><th>95% Bootstrap CI</th><th>Improved / Regressed</th></tr></thead><tbody>` +
          Object.entries(v.paired_comparisons || {}).map(([k, c]) => {
            const cls = c.mean_delta_b_minus_a >= 0 ? 'pos' : 'neg';
            return `<tr><td><strong>${k}</strong></td><td>${c.n_queries} / ${c.n_documents}</td><td class="${cls}">${c.mean_delta_b_minus_a>=0?'+':''}${c.mean_delta_b_minus_a.toFixed(4)}</td><td>[${c.ci_low.toFixed(4)}, ${c.ci_high.toFixed(4)}]</td><td>${c.improved} / ${c.regressed}</td></tr>`;
          }).join('') + `</tbody>`;

        document.getElementById('lodoTable').innerHTML =
          `<thead><tr><th>Held-Out Domain (LODO)</th><th>n</th><th>Calibrated (tau, w1) on other 3</th><th>Stage-1</th><th>Naive Override</th><th>LODO Gated</th><th>Full Z-Score</th><th>LODO Rerank Rate</th></tr></thead><tbody>` +
          Object.entries(v.leave_one_domain_out || {}).map(([dom, r]) =>
            `<tr><td><strong>${dom}</strong></td><td>${r.n}</td><td><code>(${r.cal_tau}, ${r.cal_w1})</code></td><td>${r.stage1_ndcg10.toFixed(4)}</td><td>${r.naive_ndcg10.toFixed(4)}</td><td><strong>${r.lodo_gated_ndcg10.toFixed(4)}</strong></td><td>${r.full_zscore_ndcg10.toFixed(4)}</td><td>${(r.lodo_rerank_rate*100).toFixed(1)}%</td></tr>`
          ).join('') + `</tbody>`;

        const s1Dom = v.policies[0].per_domain || {};
        const nvDom = v.policies[1].per_domain || {};
        const gtDom = gated.per_domain || {};
        const fzDom = v.policies[3].per_domain || {};
        document.getElementById('domainTable').innerHTML =
          `<thead><tr><th>Domain</th><th>n (held-out)</th><th>ColQwen2</th><th>Naive 100% Override</th><th>Full Z-Score</th><th>PageGate Gated</th><th>Gated vs Stage-1</th><th>Gated Rerank Rate</th></tr></thead><tbody>` +
          Object.keys(s1Dom).filter(d => domFilter === 'all' || d === domFilter).map(dom => {
            const delta = gtDom[dom].strict_ndcg10 - s1Dom[dom].strict_ndcg10;
            return `<tr><td><strong>${dom}</strong></td><td>${s1Dom[dom].n}</td><td>${s1Dom[dom].strict_ndcg10.toFixed(4)}</td><td>${nvDom[dom].strict_ndcg10.toFixed(4)}</td><td>${fzDom[dom].strict_ndcg10.toFixed(4)}</td><td><strong>${gtDom[dom].strict_ndcg10.toFixed(4)}</strong></td><td class="${delta>=0?'pos':'neg'}">${delta>=0?'+':''}${delta.toFixed(4)}</td><td>${(gtDom[dom].rerank_rate*100).toFixed(1)}%</td></tr>`;
          }).join('') + `</tbody>`;
      } else {
        const d = D.pilot;
        const best = d.policies.find(p => p.highlight) || d.policies[0];
        document.getElementById('kpis').innerHTML = [
          ['Historical Pilot Pool', d.corpus_label],
          ['Hardware', d.hardware_label],
          ['Pilot Strict nDCG@10', best.strict_ndcg10.toFixed(4)],
          ['Pilot Timing Type', 'REPLAYED (in-sample tau)'],
        ].map(([l,val]) => `<div class="card" style="margin:0"><div class="label">${l}</div><div class="metric">${val}</div></div>`).join('');
        document.getElementById('polTitle').textContent = 'Historical Pilot Policy Comparison (n=80 · In-Sample Threshold · Component-Timing Replay)';
        document.getElementById('policyTable').innerHTML =
          `<thead><tr><th>Policy</th><th>Rerank Rate</th><th>nDCG@1</th><th>nDCG@10</th><th>Recall@10</th><th>MRR@10</th><th>Replayed Mean (ms)</th><th>Replayed P95 (ms)</th></tr></thead><tbody>` +
          d.policies.map(p => `<tr${p.highlight?' style="background:rgba(88,166,255,.08)"':''}><td><strong>${p.name}</strong></td><td>${(p.rerank_rate*100).toFixed(0)}%</td><td>${p.strict_ndcg1.toFixed(4)}</td><td><strong>${p.strict_ndcg10.toFixed(4)}</strong></td><td>${p.macro_recall10.toFixed(4)}</td><td>${p.mrr10.toFixed(4)}</td><td>${p.latency_mean_ms}</td><td>${p.latency_p95_ms}</td></tr>`).join('') + `</tbody>`;
        document.getElementById('polNote').textContent = 'Historical exploratory pilot retained for transparency: threshold tau=1.789 was computed as the in-sample 35th percentile on these 80 queries and latencies were reconstructed as median(Stage-1) + Stage-2[qid] (REPLAYED).';
        document.getElementById('e2eCard').style.display = 'none';
        document.getElementById('ciCard').style.display = 'none';
        drawPareto(d.pareto_curve || []);
        const doms = d.domain_audit || {};
        document.getElementById('domainTable').innerHTML =
          `<thead><tr><th>Domain</th><th>n</th><th>Stage-1</th><th>Naive Override</th><th>Gated Fusion</th><th>Gated vs Stage-1</th><th>Gated Rerank Rate</th></tr></thead><tbody>` +
          Object.entries(doms).filter(([k]) => domFilter === 'all' || k === domFilter).map(([dom, m]) => {
            const delta = m.gated_ndcg - m.stage1_ndcg;
            return `<tr><td><strong>${dom}</strong></td><td>${m.n}</td><td>${m.stage1_ndcg.toFixed(4)}</td><td>${m.naive_ndcg.toFixed(4)}</td><td><strong>${m.gated_ndcg.toFixed(4)}</strong></td><td class="${delta>=0?'pos':'neg'}">${delta>=0?'+':''}${delta.toFixed(4)}</td><td>${(m.gated_rerank_rate*100).toFixed(0)}%</td></tr>`;
          }).join('') + `</tbody>`;
      }
    }

    populateDomains();
    render();
  </script>
</body>
</html>
"""


def build_site() -> None:
    if not PILOT_FILE.exists():
        raise FileNotFoundError(f"Missing {PILOT_FILE}")
    pilot = json.loads(PILOT_FILE.read_text(encoding="utf-8"))
    v2 = json.loads(V2_FILE.read_text(encoding="utf-8")) if V2_FILE.exists() else None
    payload = {"pilot": pilot, "v2": v2}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "index.html").write_text(HTML_TEMPLATE, encoding="utf-8")
    (OUT_DIR / "data.js").write_text(
        "window.PAGEGATE_DATA = " + json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    (OUT_DIR / "pareto_benchmark.json").write_text(json.dumps(pilot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if v2 is not None:
        (OUT_DIR / "benchmark_v2_summary.json").write_text(json.dumps(v2, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built PageGate-RAG Pages site in {OUT_DIR} (v2={'present' if v2 else 'pilot-only'})")


if __name__ == "__main__":
    build_site()

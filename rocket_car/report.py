"""Self-contained interactive HTML diagnostic reports for training & tuning runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_BASE_STYLE = """
:root {
  --bg: #080a0f; --panel: #10141d; --border: #202736; --text: #e6edf7;
  --muted: #8b98ae; --accent: #ff3b4e; --blue: #4ea1ff; --green: #3ddc97; --amber: #ffb020;
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 24px; background: var(--bg); color: var(--text);
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
h1 { margin: 0 0 6px; font-size: 24px; letter-spacing: -0.02em; }
h2 { margin: 24px 0 10px; font-size: 16px; color: #cfd8e8; }
.sub { color: var(--muted); margin-bottom: 18px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }
.card {
  background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px;
}
.k { font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.v { font-size: 22px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 14px; }
.chart-box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
.chart-title { font-weight: 600; margin-bottom: 8px; font-size: 13px; color: #cfd8e8; }
svg { width: 100%; height: 210px; display: block; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
th { color: var(--muted); font-weight: 600; }
.pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; background: #1c2433; color: #cfd8e8; }
.pill.good { background: rgba(61,220,151,0.16); color: var(--green); }
.pill.warn { background: rgba(255,176,32,0.16); color: var(--amber); }
.pill.bad { background: rgba(255,59,78,0.16); color: var(--accent); }
a { color: var(--blue); text-decoration: none; }
a:hover { text-decoration: underline; }
code { background: #161b26; padding: 2px 5px; border-radius: 4px; font-size: 12px; }
.legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 11px; color: var(--muted); margin-top: 6px; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
"""

_SVG_CHART_JS = """
function drawChart(id, seriesList, opts = {}) {
  const el = document.getElementById(id);
  if (!el) return;
  const W = 520, H = 200, padL = 48, padR = 14, padT = 12, padB = 26;
  const allPts = seriesList.flatMap(s => s.points).filter(p => p[1] !== null && isFinite(p[1]));
  if (allPts.length === 0) {
    el.innerHTML = `<text x="20" y="36" fill="#8b98ae" font-size="12">No data</text>`;
    return;
  }
  const xs = allPts.map(p => p[0]), ys = allPts.map(p => p[1]);
  const xMin = Math.min(...xs), xMax = Math.max(...xs) || 1;
  let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...ys);
  let yMax = opts.yMax !== undefined ? opts.yMax : Math.max(...ys);
  if (yMax - yMin < 1e-6) { yMin -= 1; yMax += 1; }
  const sx = x => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * (W - padL - padR);
  const sy = y => H - padB - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * (H - padT - padB);
  let g = '';
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    const yp = sy(yv);
    g += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="#1c2331" stroke-width="1"/>`;
    g += `<text x="${padL-6}" y="${yp+4}" text-anchor="end" fill="#8b98ae" font-size="10">${yv.toFixed(Math.abs(yv) < 10 ? 2 : 0)}</text>`;
  }
  g += `<text x="${padL}" y="${H-6}" fill="#8b98ae" font-size="10">${xMin.toFixed(0)}</text>`;
  g += `<text x="${W-padR}" y="${H-6}" text-anchor="end" fill="#8b98ae" font-size="10">${xMax.toFixed(0)}</text>`;
  if (opts.threshold !== undefined) {
    const yp = sy(opts.threshold);
    g += `<line x1="${padL}" y1="${yp}" x2="${W-padR}" y2="${yp}" stroke="#3ddc97" stroke-dasharray="4 4" stroke-width="1"/>`;
  }
  for (const s of seriesList) {
    const pts = s.points.filter(p => p[1] !== null && isFinite(p[1]));
    if (!pts.length) continue;
    const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ');
    g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`;
    if (s.dots) {
      for (const p of pts) g += `<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="2.8" fill="${s.color}"/>`;
    }
  }
  el.setAttribute('viewBox', `0 0 ${W} ${H}`);
  el.innerHTML = g;
}
"""


def write_training_report(out_path: Path, summary: dict[str, Any]) -> Path:
    """Write a complete single-file HTML diagnostic report for a PPO training run."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(summary)
    sr_pct = summary["best_eval_sr"] * 100.0
    pill_cls = "good" if sr_pct >= 95.0 else ("warn" if sr_pct >= 50.0 else "bad")
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Rocket Car RL — {summary['level']} (seed {summary['seed']})</title>
<style>{_BASE_STYLE}</style>
</head>
<body>
  <h1>{summary['level']} <span class="pill {pill_cls}">Best Eval {sr_pct:.1f}%</span></h1>
  <div class="sub">
    Seed <code>{summary['seed']}</code> · Device <code>{summary['device']}</code> ·
    Git <code>{summary['git_hash']}</code> · Final difficulty <code>{summary['final_difficulty']}</code>
  </div>

  <div class="grid">
    <div class="card"><div class="k">Best Eval Success</div><div class="v">{sr_pct:.1f}%</div></div>
    <div class="card"><div class="k">Throughput</div><div class="v">{summary['sps']:,.0f} sps</div></div>
    <div class="card"><div class="k">Total Steps</div><div class="v">{summary['total_steps']:,}</div></div>
    <div class="card"><div class="k">Wall Time</div><div class="v">{summary['elapsed_s']:.1f} s</div></div>
    <div class="card"><div class="k">Peak RSS</div><div class="v">{summary['peak_rss_mb']:.0f} MiB</div></div>
    <div class="card"><div class="k">Sim / Inf / Upd</div><div class="v" style="font-size:15px">{summary['time_sim_s']:.1f}s / {summary['time_inf_s']:.1f}s / {summary['time_upd_s']:.1f}s</div></div>
  </div>

  <div class="charts">
    <div class="chart-box">
      <div class="chart-title">Success Rate (Eval vs Train) &amp; Curriculum Difficulty</div>
      <svg id="c_sr"></svg>
      <div class="legend">
        <span><i class="dot" style="background:#3ddc97"></i>Eval SR</span>
        <span><i class="dot" style="background:#4ea1ff"></i>Train SR</span>
        <span><i class="dot" style="background:#ffb020"></i>Difficulty</span>
      </div>
    </div>
    <div class="chart-box">
      <div class="chart-title">Episode Return</div>
      <svg id="c_ret"></svg>
    </div>
    <div class="chart-box">
      <div class="chart-title">Per-Term Reward Curves (mean/step)</div>
      <svg id="c_terms"></svg>
      <div class="legend" id="terms_legend"></div>
    </div>
    <div class="chart-box">
      <div class="chart-title">PPO Diagnostics (KL / Entropy / Value Loss)</div>
      <svg id="c_ppo"></svg>
      <div class="legend">
        <span><i class="dot" style="background:#ff3b4e"></i>KL×10</span>
        <span><i class="dot" style="background:#4ea1ff"></i>Entropy</span>
        <span><i class="dot" style="background:#ffb020"></i>VF Loss</span>
      </div>
    </div>
  </div>

  <div class="charts" style="margin-top:14px">
    <div class="chart-box">
      <div class="chart-title">Reward Weights (Active)</div>
      <table id="t_weights"></table>
    </div>
    <div class="chart-box">
      <div class="chart-title">Recorded Replays &amp; Eval Outcomes</div>
      <div id="replays_list" style="margin-bottom:10px"></div>
      <div id="timing_breakdown" style="color:#8b98ae;font-size:12px"></div>
    </div>
  </div>

<script>
const D = {data_json};
{_SVG_CHART_JS}
const H = D.history || [];
drawChart('c_sr', [
  {{ color: '#3ddc97', dots: true, points: H.filter(h => h.eval_sr !== null).map(h => [h.steps, h.eval_sr]) }},
  {{ color: '#4ea1ff', points: H.map(h => [h.steps, h.train_sr]) }},
  {{ color: '#ffb020', points: H.map(h => [h.steps, h.difficulty]) }},
], {{ yMin: 0, yMax: 1.02, threshold: 0.95 }});
drawChart('c_ret', [
  {{ color: '#4ea1ff', points: H.map(h => [h.steps, h.mean_return]) }},
]);
const palette = ['#3ddc97', '#4ea1ff', '#ffb020', '#ff3b4e', '#a78bfa', '#38bdf8', '#fb7185', '#facc15'];
const termKeys = H.length ? Object.keys(H[0].reward_terms || {{}}) : [];
drawChart('c_terms', termKeys.map((k, i) => ({{
  color: palette[i % palette.length],
  points: H.map(h => [h.steps, (h.reward_terms || {{}})[k] ?? 0]),
}})));
document.getElementById('terms_legend').innerHTML = termKeys.map((k, i) =>
  `<span><i class="dot" style="background:${{palette[i % palette.length]}}"></i>${{k}}</span>`).join('');
drawChart('c_ppo', [
  {{ color: '#ff3b4e', points: H.map(h => [h.steps, h.kl * 10]) }},
  {{ color: '#4ea1ff', points: H.map(h => [h.steps, h.entropy]) }},
  {{ color: '#ffb020', points: H.map(h => [h.steps, h.vf_loss]) }},
]);
document.getElementById('t_weights').innerHTML =
  '<tr><th>Weight</th><th>Value</th></tr>' +
  Object.entries(D.reward_weights || {{}}).map(([k, v]) => `<tr><td><code>${{k}}</code></td><td>${{v.toFixed(4)}}</td></tr>`).join('');
document.getElementById('replays_list').innerHTML = (D.replay_files || []).length
  ? D.replay_files.map(f => `<div style="margin:3px 0"><a href="${{f}}">${{f}}</a></div>`).join('')
  : '<span style="color:#8b98ae">No replays saved.</span>';
const totT = Math.max(0.01, D.time_sim_s + D.time_inf_s + D.time_upd_s);
document.getElementById('timing_breakdown').innerHTML =
  `Time share — Sim: ${{(D.time_sim_s/totT*100).toFixed(1)}}% · Inf: ${{(D.time_inf_s/totT*100).toFixed(1)}}% · Upd: ${{(D.time_upd_s/totT*100).toFixed(1)}}%<br/>` +
  `Device benchmark: <code>${{JSON.stringify(D.device_bench)}}</code>`;
</script>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def write_morning_report(out_path: Path, report_data: dict[str, Any]) -> Path:
    """Write the Milestone 5 one-page morning comparison report (Gemma vs Random Search)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(report_data)
    g_best = report_data.get("gemma_best_sr", 0.0) * 100.0
    r_best = report_data.get("random_best_sr", 0.0) * 100.0
    verdict = report_data.get("verdict", "")
    v_cls = "good" if g_best > r_best else ("warn" if abs(g_best - r_best) < 1e-6 else "bad")
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Morning Reward Tuning Report — {report_data['level']}</title>
<style>{_BASE_STYLE}</style>
</head>
<body>
  <h1>Morning Report: {report_data['level']} <span class="pill {v_cls}">{verdict}</span></h1>
  <div class="sub">
    Model <code>{report_data.get('model_name', 'gemma4:e2b')}</code> ·
    Objective: {report_data.get('objective_text', '')}
  </div>

  <div class="grid">
    <div class="card"><div class="k">Gemma Best Eval SR</div><div class="v">{g_best:.1f}%</div></div>
    <div class="card"><div class="k">Random Best Eval SR</div><div class="v">{r_best:.1f}%</div></div>
    <div class="card"><div class="k">Rounds / Candidates</div><div class="v">{report_data.get('rounds', 0)} / {report_data.get('total_candidates', 0)}</div></div>
    <div class="card"><div class="k">Total Wall Time</div><div class="v">{report_data.get('elapsed_s', 0):.1f} s</div></div>
    <div class="card"><div class="k">Invalid JSON Recovered</div><div class="v">{report_data.get('invalid_json_count', 0)}</div></div>
    <div class="card"><div class="k">Delta (Gemma - Random)</div><div class="v">{g_best - r_best:+.1f}%</div></div>
  </div>

  <div class="charts">
    <div class="chart-box">
      <div class="chart-title">Best Evaluation Success Over Compute Steps (Gemma vs Random Search)</div>
      <svg id="c_cmp"></svg>
      <div class="legend">
        <span><i class="dot" style="background:#3ddc97"></i>Gemma 4 E2B</span>
        <span><i class="dot" style="background:#ff3b4e"></i>Random Search Baseline</span>
      </div>
    </div>
    <div class="chart-box">
      <div class="chart-title">Best Reward Weights vs Defaults</div>
      <table id="t_diff"></table>
    </div>
  </div>

  <div class="charts" style="margin-top:14px">
    <div class="chart-box">
      <div class="chart-title">Outcome Clusters (Best Gemma Round)</div>
      <div id="clusters"></div>
    </div>
    <div class="chart-box">
      <div class="chart-title">Top Attempts &amp; Replays</div>
      <table id="t_top"></table>
    </div>
  </div>

<script>
const D = {data_json};
{_SVG_CHART_JS}
drawChart('c_cmp', [
  {{ color: '#3ddc97', dots: true, points: (D.gemma_curve || []).map(p => [p.budget_steps, p.best_sr]) }},
  {{ color: '#ff3b4e', dots: true, points: (D.random_curve || []).map(p => [p.budget_steps, p.best_sr]) }},
], {{ yMin: 0, yMax: 1.02 }});
const defW = D.default_weights || {{}}, bestW = D.gemma_best_weights || {{}};
document.getElementById('t_diff').innerHTML =
  '<tr><th>Weight</th><th>Default</th><th>Best Gemma</th><th>Delta</th></tr>' +
  Object.keys(defW).map(k => {{
    const a = defW[k] ?? 0, b = bestW[k] ?? a;
    return `<tr><td><code>${{k}}</code></td><td>${{a.toFixed(4)}}</td><td>${{b.toFixed(4)}}</td><td>${{(b-a)>=0?'+':''}}${{(b-a).toFixed(4)}}</td></tr>`;
  }}).join('');
document.getElementById('clusters').innerHTML = (D.last_clusters || []).map(c =>
  `<div style="padding:6px 0;border-bottom:1px solid #202736"><b>${{c.count}} cars:</b> ${{c.summary}}</div>`).join('') || '<span style="color:#8b98ae">No clusters recorded.</span>';
document.getElementById('t_top').innerHTML =
  '<tr><th>Source</th><th>Round</th><th>Eval SR</th><th>Report</th></tr>' +
  (D.top_attempts || []).map(a =>
    `<tr><td>${{a.source}}</td><td>${{a.round}}</td><td>${{(a.eval_sr*100).toFixed(1)}}%</td><td><a href="${{a.report_rel}}">report</a></td></tr>`).join('');
</script>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path

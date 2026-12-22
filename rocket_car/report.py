"""Self-contained interactive HTML diagnostic reports for training & tuning runs."""

from __future__ import annotations

import base64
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


def write_simulation_html(
    out_path: Path,
    replay_json_path: Path,
    title: str | None = None,
    back_report_rel: str | None = "report.html",
) -> Path:
    """Write a 100% standalone interactive 3D HTML simulation replay that opens directly over file://."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = json.loads(replay_json_path.read_text(encoding="utf-8"))
    bin_path = replay_json_path.parent / header["bin_file"]
    bin_b64 = base64.b64encode(bin_path.read_bytes()).decode("ascii")
    # Strip heavy debug_car0 if huge? It's tiny (~20 KB for 300 frames). Keep it inline!
    header_json = json.dumps(header, separators=(",", ":"))
    page_title = title or f"Simulation — {header.get('level_name', 'replay')}"
    back_link = (
        f'<a class="btn-link" href="{back_report_rel}">Report</a>'
        if back_report_rel
        else ""
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{page_title}</title>
<style>
  :root {{
    --bg: #040507; --panel: rgba(14,18,26,0.88); --border: rgba(255,255,255,0.12);
    --text: #e6edf7; --muted: #8b98ae; --accent: #ff3b4e; --blue: #4ea1ff; --green: #3ddc97;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin:0; padding:0; width:100%; height:100%; overflow:hidden; background:var(--bg); color:var(--text);
    font: 12px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  canvas {{ display:block; width:100%; height:100%; cursor:grab; }}
  canvas:active {{ cursor:grabbing; }}
  .hud {{ position:fixed; background:var(--panel); border:1px solid var(--border); border-radius:10px;
    padding:10px 12px; backdrop-filter: blur(8px); }}
  .tl {{ top:12px; left:12px; max-width:340px; }}
  .tr {{ top:12px; right:12px; display:flex; flex-direction:column; gap:6px; align-items:flex-end; }}
  .bot {{ bottom:12px; left:50%; transform:translateX(-50%); display:flex; align-items:center; gap:8px; width:min(760px, calc(100vw - 24px)); }}
  .title {{ font-weight:700; font-size:13px; letter-spacing:0.02em; display:flex; align-items:center; gap:8px; }}
  .dot-live {{ width:8px; height:8px; border-radius:50%; background:var(--accent); display:inline-block; box-shadow:0 0 8px var(--accent); }}
  .sub {{ color:var(--muted); margin-top:2px; font-size:11px; }}
  .row {{ display:flex; gap:4px; flex-wrap:wrap; }}
  button, .btn-link {{
    background:rgba(255,255,255,0.06); color:var(--text); border:1px solid var(--border); border-radius:6px;
    padding:4px 9px; font:inherit; cursor:pointer; text-decoration:none; display:inline-block;
  }}
  button:hover, .btn-link:hover {{ background:rgba(255,255,255,0.12); }}
  button.active {{ background:rgba(78,161,255,0.28); border-color:var(--blue); color:#fff; }}
  input[type=range] {{ flex:1; accent-color:var(--blue); }}
  .tel {{ width:245px; font-variant-numeric: tabular-nums; }}
  .kv {{ display:grid; grid-template-columns: 1fr 1fr; gap:4px 8px; margin-bottom:6px; }}
  .k {{ font-size:10px; text-transform:uppercase; color:var(--muted); }}
  .v {{ font-weight:600; font-size:12px; }}
  .wc-row {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:4px; margin:4px 0 6px; }}
  .wc {{ text-align:center; padding:2px 0; border-radius:4px; font-size:10px; border:1px solid var(--border); color:var(--muted); }}
  .wc.on {{ background:rgba(61,220,151,0.22); border-color:var(--green); color:var(--green); }}
  .wc.hit {{ background:rgba(255,59,78,0.28); border-color:var(--accent); color:#ff7b88; }}
  .hc-row {{ grid-template-columns: repeat(7, 1fr); }}
  .bar {{ display:flex; align-items:center; gap:6px; font-size:10px; margin:2px 0; }}
  .bar span:first-child {{ width:34px; color:var(--muted); }}
  .track {{ flex:1; height:5px; background:rgba(255,255,255,0.08); border-radius:3px; overflow:hidden; }}
  .fill {{ height:100%; background:#8ec5ff; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:11px; color:var(--muted); }}
</style>
</head>
<body>
<canvas id="c"></canvas>

<div class="hud tl">
  <div class="title"><span class="dot-live"></span><span id="h-title"></span></div>
  <div class="sub" id="h-sub"></div>
</div>

<div class="hud tr">
  <div class="row">
    {back_link}
    <button id="b-orbit" class="active">Orbit</button>
    <button id="b-follow">Follow</button>
    <button id="b-rays" class="active">Rays</button>
  </div>
  <div class="row">
    <button id="b-c1">1</button>
    <button id="b-c50" class="active">50</button>
    <button id="b-call">All</button>
  </div>
  <div class="tel" id="tel">
    <div class="kv">
      <div><div class="k">Speed</div><div class="v" id="t-spd">0.0 m/s</div></div>
      <div><div class="k">Suction</div><div class="v" id="t-suc">0%</div></div>
      <div><div class="k">Reward</div><div class="v" id="t-rew">0.00</div></div>
      <div><div class="k">Status</div><div class="v" id="t-flg">—</div></div>
    </div>
    <div class="wc-row">
      <div class="wc" id="wc0">FL</div><div class="wc" id="wc1">FR</div>
      <div class="wc" id="wc2">RL</div><div class="wc" id="wc3">RR</div>
    </div>
    <div class="wc-row hc-row">
      <div class="wc" id="hc0">F</div><div class="wc" id="hc1">B</div>
      <div class="wc" id="hc2">L</div><div class="wc" id="hc3">R</div>
      <div class="wc" id="hc4">TOP</div><div class="wc" id="hc5">BOT</div>
      <div class="wc" id="hc6">HULL</div>
    </div>
    <div id="t-thr"></div>
    <div class="sub" id="t-terms" style="margin-top:6px"></div>
  </div>
</div>

<div class="hud bot">
  <button id="b-play">Pause</button>
  <input id="scrub" type="range" min="0" max="1" value="0" step="1"/>
  <span class="mono" id="f-read">0 / 0</span>
  <button data-spd="0.1">0.1x</button>
  <button data-spd="0.25">0.25x</button>
  <button data-spd="0.5">0.5x</button>
  <button data-spd="1" class="active">1x</button>
</div>

<script>
const HDR = {header_json};
const BIN_B64 = "{bin_b64}";
function decodeF32(b64) {{
  const binStr = atob(b64);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}}
const DATA = decodeF32(BIN_B64);
const NF = HDR.num_frames, NC = HDR.num_cars, FPC = HDR.floats_per_car;
const FPS = HDR.fps || 30;
const WLD = HDR.world || {{ boxes: [], arcs: [], goal: [0,0,0], goal_radius: 2 }};
const RAY_DIRS = HDR.obs_ray_dirs || [];
const RAY_MAX = HDR.obs_ray_max_dist || 40;
const DBG0 = HDR.debug_car0 || [];

// Exact Tesla nozzle layout: 4 back, 2 front, 4 left edge pointing back, 4 right edge pointing back, 2 underbody
const NOZZLES = [
  {{ p:[-0.56,-0.02,-2.14], d:[0,0,-1], g:0, s:0, l:1.45 }},
  {{ p:[-0.20,-0.02,-2.15], d:[0,0,-1], g:0, s:0, l:1.65 }},
  {{ p:[ 0.20,-0.02,-2.15], d:[0,0,-1], g:0, s:0, l:1.65 }},
  {{ p:[ 0.56,-0.02,-2.14], d:[0,0,-1], g:0, s:0, l:1.45 }},
  {{ p:[-0.46,-0.08, 2.10], d:[0,0, 1], g:1, s:0, l:0.75 }},
  {{ p:[ 0.46,-0.08, 2.10], d:[0,0, 1], g:1, s:0, l:0.75 }},
  {{ p:[ 0.96,-0.02, 0.95], d:[ 0.1,0,-0.995], g:2, s:0.55, l:0.65 }},
  {{ p:[ 0.96,-0.02, 0.32], d:[ 0.1,0,-0.995], g:2, s:0.55, l:0.65 }},
  {{ p:[ 0.96,-0.02,-0.32], d:[ 0.1,0,-0.995], g:2, s:0.55, l:0.65 }},
  {{ p:[ 0.96,-0.02,-0.95], d:[ 0.1,0,-0.995], g:2, s:0.55, l:0.65 }},
  {{ p:[-0.96,-0.02, 0.95], d:[-0.1,0,-0.995], g:3, s:0.55, l:0.65 }},
  {{ p:[-0.96,-0.02, 0.32], d:[-0.1,0,-0.995], g:3, s:0.55, l:0.65 }},
  {{ p:[-0.96,-0.02,-0.32], d:[-0.1,0,-0.995], g:3, s:0.55, l:0.65 }},
  {{ p:[-0.96,-0.02,-0.95], d:[-0.1,0,-0.995], g:3, s:0.55, l:0.65 }},
  {{ p:[ 0.0,-0.35, 1.4], d:[0,-1,0], g:4, s:0, l:0.75 }},
  {{ p:[ 0.0,-0.35,-1.4], d:[0,-1,0], g:5, s:0, l:0.75 }},
];

document.getElementById('h-title').textContent = HDR.level_name || 'Simulation Replay';
document.getElementById('h-sub').textContent =
  `${{HDR.caption || ''}} · ${{NC}} cars · ${{NF}} frames · Training time: ${{(HDR.training_time_s||0).toFixed(1)}}s`;
const scrub = document.getElementById('scrub');
scrub.max = Math.max(0, NF - 1);

const thrNames = ['Rear','Front','Left','Right','UndF','UndR'];
const thrEl = document.getElementById('t-thr');
thrEl.innerHTML = thrNames.map((n,i) =>
  `<div class="bar"><span>${{n}}</span><div class="track"><div class="fill" id="tb${{i}}" style="width:0%"></div></div><span class="mono" id="tv${{i}}">0.00</span></div>`).join('');

const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
let W = 1280, H = 720, DPR = 1;
function resize() {{
  DPR = Math.min(window.devicePixelRatio || 1, 2);
  W = window.innerWidth; H = window.innerHeight;
  canvas.width = Math.floor(W * DPR); canvas.height = Math.floor(H * DPR);
  ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
}}
window.addEventListener('resize', resize); resize();

let playing = true, speed = 1, frameF = 0, camMode = 'orbit', showRays = true, showCars = Math.min(50, NC);
let yaw = -0.68, pitch = 0.42, dist = 38;
let target = [WLD.goal[0]*0.3, 1.5, WLD.goal[2]*0.4];
let dragging = false, lx = 0, ly = 0;

canvas.addEventListener('pointerdown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('pointerup', () => dragging = false);
window.addEventListener('pointermove', e => {{
  if (!dragging) return;
  yaw -= (e.clientX - lx) * 0.006;
  pitch = Math.max(0.06, Math.min(1.45, pitch + (e.clientY - ly) * 0.006));
  lx = e.clientX; ly = e.clientY;
}});
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  dist = Math.max(5, Math.min(120, dist * (1 + e.deltaY * 0.001)));
}}, {{ passive: false }});

const setActive = (ids, activeId) => ids.forEach(id => document.getElementById(id).classList.toggle('active', id === activeId));
document.getElementById('b-play').onclick = e => {{ playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; }};
document.getElementById('b-orbit').onclick = () => {{ camMode = 'orbit'; setActive(['b-orbit','b-follow'], 'b-orbit'); }};
document.getElementById('b-follow').onclick = () => {{ camMode = 'follow'; setActive(['b-orbit','b-follow'], 'b-follow'); }};
document.getElementById('b-rays').onclick = e => {{ showRays = !showRays; e.target.classList.toggle('active', showRays); }};
document.getElementById('b-c1').onclick = () => {{ showCars = 1; setActive(['b-c1','b-c50','b-call'], 'b-c1'); }};
document.getElementById('b-c50').onclick = () => {{ showCars = Math.min(50, NC); setActive(['b-c1','b-c50','b-call'], 'b-c50'); }};
document.getElementById('b-call').onclick = () => {{ showCars = NC; setActive(['b-c1','b-c50','b-call'], 'b-call'); }};
scrub.oninput = () => {{ frameF = Number(scrub.value); }};
document.querySelectorAll('[data-spd]').forEach(btn => {{
  btn.onclick = () => {{
    speed = Number(btn.dataset.spd);
    document.querySelectorAll('[data-spd]').forEach(b => b.classList.toggle('active', b === btn));
  }};
}});

function qRot(q, v) {{
  const qw=q[0], qx=q[1], qy=q[2], qz=q[3];
  const vx=v[0], vy=v[1], vz=v[2];
  const ix = qw*vx + qy*vz - qz*vy;
  const iy = qw*vy + qz*vx - qx*vz;
  const iz = qw*vz + qx*vy - qy*vx;
  const iw = -qx*vx - qy*vy - qz*vz;
  return [
    ix*qw + iw*(-qx) + iy*(-qz) - iz*(-qy),
    iy*qw + iw*(-qy) + iz*(-qx) - ix*(-qz),
    iz*qw + iw*(-qz) + ix*(-qy) - iy*(-qx),
  ];
}}
function m3Rot(r, v) {{
  return [
    r[0]*v[0] + r[1]*v[1] + r[2]*v[2],
    r[3]*v[0] + r[4]*v[1] + r[5]*v[2],
    r[6]*v[0] + r[7]*v[1] + r[8]*v[2],
  ];
}}
function norm3(v) {{ const l = Math.hypot(v[0],v[1],v[2]) || 1; return [v[0]/l, v[1]/l, v[2]/l]; }}
function cross(a,b) {{ return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }}
function dot(a,b) {{ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }}

function makeCam(eye, tgt) {{
  const fwd = norm3([tgt[0]-eye[0], tgt[1]-eye[1], tgt[2]-eye[2]]);
  const right = norm3(cross(fwd, [0,1,0]));
  const up = cross(right, fwd);
  const f = Math.min(W, H) * 0.92;
  return p => {{
    const d = [p[0]-eye[0], p[1]-eye[1], p[2]-eye[2]];
    const z = dot(d, fwd);
    if (z <= 0.15) return null;
    const x = dot(d, right), y = dot(d, up);
    return [W*0.5 + (x / z) * f, H*0.5 - (y / z) * f, z];
  }};
}}

function drawQuad(proj, pts, fill, stroke, lw=1) {{
  const sp = pts.map(proj);
  if (sp.some(p => !p)) return false;
  ctx.beginPath();
  ctx.moveTo(sp[0][0], sp[0][1]);
  for (let i=1;i<sp.length;i++) ctx.lineTo(sp[i][0], sp[i][1]);
  ctx.closePath();
  if (fill) {{ ctx.fillStyle = fill; ctx.fill(); }}
  if (stroke) {{ ctx.strokeStyle = stroke; ctx.lineWidth = lw; ctx.stroke(); }}
  return true;
}}

function drawBox(proj, b) {{
  const c = b.center, h = b.half, r = b.rot;
  const signs = [
    [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
    [-1,-1, 1],[1,-1, 1],[1,1, 1],[-1,1, 1],
  ];
  const v = signs.map(s => {{
    const o = m3Rot(r, [s[0]*h[0], s[1]*h[1], s[2]*h[2]]);
    return [c[0]+o[0], c[1]+o[1], c[2]+o[2]];
  }});
  const isSlab = h[0] > 6 && h[2] > 6 && h[1] < 1.2;
  const faces = [[4,5,6,7],[0,3,2,1],[3,7,6,2],[0,1,5,4],[1,2,6,5],[0,4,7,3]];
  for (let i=0;i<faces.length;i++) {{
    const f = faces[i];
    const fill = i === 2 ? (isSlab ? '#182130' : '#1b2434') : '#101621';
    drawQuad(proj, [v[f[0]],v[f[1]],v[f[2]],v[f[3]]], fill, 'rgba(255,59,78,0.82)', isSlab ? 1.5 : 1.0);
  }}
  if (isSlab) {{
    // Faint pale inner border line
    const inset = 0.85;
    const iv = [[-1,1,-1],[1,1,-1],[1,1,1],[-1,1,1]].map(s => {{
      const o = m3Rot(r, [s[0]*(h[0]-inset), s[1]*h[1]+0.02, s[2]*(h[2]-inset)]);
      return [c[0]+o[0], c[1]+o[1], c[2]+o[2]];
    }});
    drawQuad(proj, iv, null, 'rgba(210,224,245,0.22)', 1);
  }}
}}

function drawArc(proj, a) {{
  const c = a.center, r = a.rot, [rad, hw, ht, thC, thH] = a.params;
  const segs = 18;
  for (let i=0;i<segs;i++) {{
    const t0 = thC - thH + (i/segs)*(2*thH);
    const t1 = thC - thH + ((i+1)/segs)*(2*thH);
    const rin = rad - ht;
    const pts = [
      [-hw, rin*Math.cos(t0), rin*Math.sin(t0)],
      [ hw, rin*Math.cos(t0), rin*Math.sin(t0)],
      [ hw, rin*Math.cos(t1), rin*Math.sin(t1)],
      [-hw, rin*Math.cos(t1), rin*Math.sin(t1)],
    ].map(p => {{ const o = m3Rot(r, p); return [c[0]+o[0], c[1]+o[1], c[2]+o[2]]; }});
    drawQuad(proj, pts, 'rgba(165,175,190,0.45)', 'rgba(255,59,78,0.75)', 1.2);
  }}
}}

function sampleCar(fi, ci) {{
  const base = (fi * NC + ci) * FPC;
  return DATA.subarray(base, base + FPC);
}}

function drawCar(proj, row, isHero, timeS) {{
  const pos = [row[0], row[1], row[2]];
  const q = [row[3], row[4], row[5], row[6]];
  const flg = row[23] | 0;
  const succ = (flg & 2) !== 0;
  const suc = row[19];
  const sn = [row[20], row[21], row[22]];
  const xf = p => {{ const r = qRot(q, p); return [pos[0]+r[0], pos[1]+r[1], pos[2]+r[2]]; }};

  // Car hull (white wedge with black glass canopy + red rear light bar)
  const hx=0.94, hy0=-0.26, hy1=0.30, hz=2.10;
  const v = [
    [-hx,hy0,-hz],[hx,hy0,-hz],[hx,hy1,-hz],[-hx,hy1,-hz],
    [-hx,hy0, hz],[hx,hy0, hz],[hx,0.14,hz],[-hx,0.14,hz],
  ].map(xf);
  const paint = succ ? '#b9ffd8' : (isHero ? '#eef3fa' : '#cbd4e2');
  const sidePaint = succ ? '#6fd4a0' : '#a9b4c4';
  drawQuad(proj, [v[0],v[1],v[5],v[4]], '#10141c', null);
  drawQuad(proj, [v[0],v[4],v[7],v[3]], sidePaint, 'rgba(0,0,0,0.35)', 0.7);
  drawQuad(proj, [v[1],v[2],v[6],v[5]], sidePaint, 'rgba(0,0,0,0.35)', 0.7);
  drawQuad(proj, [v[4],v[5],v[6],v[7]], paint, 'rgba(0,0,0,0.3)', 0.7);
  drawQuad(proj, [v[3],v[7],v[6],v[2]], paint, 'rgba(0,0,0,0.2)', 0.6);
  drawQuad(proj, [v[0],v[3],v[2],v[1]], '#1a202c', null);

  // Black glass canopy
  const cTop = [
    [-0.68, 0.30,  1.02],[0.68, 0.30,  1.02],
    [ 0.62, 0.64, -0.35],[-0.62, 0.64, -0.35],
    [ 0.64, 0.32, -1.78],[-0.64, 0.32, -1.78],
  ].map(xf);
  drawQuad(proj, [cTop[0],cTop[1],cTop[2],cTop[3]], '#090d14', 'rgba(200,220,255,0.22)', 0.6);
  drawQuad(proj, [cTop[3],cTop[2],cTop[4],cTop[5]], '#0d131d', null);

  // Glowing red rear light bar
  const tl = [xf([-0.84, 0.21, -2.14]), xf([0.84, 0.21, -2.14])];
  const spL = proj(tl[0]), spR = proj(tl[1]);
  if (spL && spR) {{
    ctx.strokeStyle = '#ff3347'; ctx.lineWidth = isHero ? 3.5 : 2;
    ctx.shadowColor = '#ff2238'; ctx.shadowBlur = 10;
    ctx.beginPath(); ctx.moveTo(spL[0], spL[1]); ctx.lineTo(spR[0], spR[1]); ctx.stroke();
    ctx.shadowBlur = 0;
  }}

  // Thruster jets: 4 back, 2 front, 4 left edge pointing back, 4 right edge pointing back, 2 underbody
  const rearLv = row[13];
  for (let i=0;i<NOZZLES.length;i++) {{
    const nz = NOZZLES[i];
    const lv = Math.max(row[13 + nz.g] || 0, nz.s * (rearLv || 0));
    if (lv < 0.04) continue;
    const w0 = xf(nz.p);
    const len = (0.22 + nz.l * lv) * (0.9 + 0.1 * Math.sin(timeS * 48 + i * 2.3));
    const dir = qRot(q, nz.d);
    const w1 = [w0[0]+dir[0]*len, w0[1]+dir[1]*len, w0[2]+dir[2]*len];
    const s0 = proj(w0), s1 = proj(w1);
    if (!s0 || !s1) continue;
    const grad = ctx.createLinearGradient(s0[0], s0[1], s1[0], s1[1]);
    grad.addColorStop(0, `rgba(255,255,255,${{Math.min(1, 0.55 + lv*0.45)}})`);
    grad.addColorStop(1, 'rgba(140,190,255,0)');
    ctx.strokeStyle = grad;
    ctx.lineWidth = (nz.g === 0 ? 3.2 : 2.0) * (isHero ? 1.25 : 0.85);
    ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(s0[0], s0[1]); ctx.lineTo(s1[0], s1[1]); ctx.stroke();
  }}

  // Inward suction specks
  if (suc > 0.05) {{
    const t1 = norm3(Math.abs(sn[1]) < 0.9 ? cross(sn,[0,1,0]) : cross(sn,[1,0,0]));
    const t2 = cross(sn, t1);
    const nPts = isHero ? 36 : 10;
    ctx.fillStyle = `rgba(220,238,255,${{Math.min(0.9, suc * 0.85)}})`;
    for (let k=0;k<nPts;k++) {{
      const ph = ((timeS * (1.2 + suc * 1.4) + k * 0.37) % 1);
      const r = (1 - ph * ph) * 2.2 + 0.15;
      const ang = k * 2.39996;
      const px = pos[0] - sn[0]*0.32 + (t1[0]*Math.cos(ang) + t2[0]*Math.sin(ang))*r;
      const py = pos[1] - sn[1]*0.32 + (t1[1]*Math.cos(ang) + t2[1]*Math.sin(ang))*r;
      const pz = pos[2] - sn[2]*0.32 + (t1[2]*Math.cos(ang) + t2[2]*Math.sin(ang))*r;
      const sp = proj([px, py, pz]);
      if (sp) ctx.fillRect(sp[0]-1, sp[1]-1, 2, 2);
    }}
  }}
}}

let lastT = performance.now();
function tick(now) {{
  const dt = Math.min(0.05, (now - lastT) * 0.001);
  lastT = now;
  if (playing && NF > 1) {{
    frameF = (frameF + dt * FPS * speed) % NF;
    scrub.value = String(Math.floor(frameF));
  }}
  const fi = Math.min(NF - 1, Math.max(0, Math.floor(frameF)));
  const row0 = NF > 0 ? sampleCar(fi, 0) : null;
  if (camMode === 'follow' && row0) {{
    target = [row0[0], row0[1] + 0.6, row0[2]];
  }}
  const eye = [
    target[0] + dist * Math.cos(pitch) * Math.sin(yaw),
    target[1] + dist * Math.sin(pitch),
    target[2] + dist * Math.cos(pitch) * Math.cos(yaw),
  ];
  const proj = makeCam(eye, target);

  ctx.fillStyle = '#040507';
  ctx.fillRect(0, 0, W, H);

  for (const b of WLD.boxes) drawBox(proj, b);
  for (const a of WLD.arcs) drawArc(proj, a);

  // Glowing goal marker
  const gp = proj(WLD.goal);
  if (gp) {{
    const gr = ctx.createRadialGradient(gp[0], gp[1], 2, gp[0], gp[1], 42);
    gr.addColorStop(0, 'rgba(220,245,255,0.95)');
    gr.addColorStop(0.35, 'rgba(90,170,255,0.45)');
    gr.addColorStop(1, 'rgba(90,170,255,0)');
    ctx.fillStyle = gr;
    ctx.beginPath(); ctx.arc(gp[0], gp[1], 42, 0, Math.PI*2); ctx.fill();
  }}

  if (NF > 0) {{
    const count = Math.min(showCars, NC);
    const items = [];
    for (let ci=0; ci<count; ci++) {{
      const row = sampleCar(fi, ci);
      const d2 = (row[0]-eye[0])**2 + (row[1]-eye[1])**2 + (row[2]-eye[2])**2;
      items.push({{ ci, row, d2 }});
    }}
    items.sort((a,b) => b.d2 - a.d2);
    for (const it of items) drawCar(proj, it.row, it.ci === 0, now * 0.001);

    // Observation rays for car 0
    if (showRays && row0 && DBG0[fi] && DBG0[fi].rays) {{
      const pos0 = [row0[0], row0[1], row0[2]];
      const q0 = [row0[3], row0[4], row0[5], row0[6]];
      const sp0 = proj(pos0);
      if (sp0) {{
        for (let r=0; r<Math.min(RAY_DIRS.length, DBG0[fi].rays.length); r++) {{
          const nd = DBG0[fi].rays[r];
          const wdir = qRot(q0, RAY_DIRS[r]);
          const len = Math.min(RAY_MAX, Math.max(0.5, nd * RAY_MAX));
          const sp1 = proj([pos0[0]+wdir[0]*len, pos0[1]+wdir[1]*len, pos0[2]+wdir[2]*len]);
          if (!sp1) continue;
          ctx.strokeStyle = nd < 0.25 ? 'rgba(255,190,60,0.65)' : 'rgba(90,220,180,0.32)';
          ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(sp0[0], sp0[1]); ctx.lineTo(sp1[0], sp1[1]); ctx.stroke();
        }}
      }}
    }}

    // Update car-0 telemetry
    if (row0) {{
      document.getElementById('f-read').textContent = `${{fi}} / ${{Math.max(0,NF-1)}}`;
      document.getElementById('t-spd').textContent = `${{row0[24].toFixed(1)}} m/s`;
      document.getElementById('t-suc').textContent = `${{Math.round(row0[19]*100)}}%`;
      document.getElementById('t-rew').textContent = row0[25].toFixed(3);
      const flg = row0[23] | 0;
      document.getElementById('t-flg').textContent = (flg & 2) ? 'SUCCESS' : ((flg & 1) ? 'ALIVE' : 'DONE');
      for (let w=0; w<4; w++) document.getElementById('wc'+w).classList.toggle('on', (flg & (4 << w)) !== 0);
      const hc = (DBG0[fi] && DBG0[fi].hull_collision) || [0,0,0,0,0,0,0];
      for (let h=0; h<7; h++) document.getElementById('hc'+h).classList.toggle('hit', (hc[h] || 0) > 0.5);
      for (let t=0; t<6; t++) {{
        const lv = Math.max(0, Math.min(1, row0[13+t] || 0));
        document.getElementById('tb'+t).style.width = `${{lv*100}}%`;
        document.getElementById('tv'+t).textContent = lv.toFixed(2);
      }}
      const terms = (DBG0[fi] && DBG0[fi].terms) ? Object.entries(DBG0[fi].terms).map(([k,v])=>`${{k}}:${{v.toFixed(3)}}`).join(' · ') : '';
      document.getElementById('t-terms').textContent = terms;
    }}
  }}
  requestAnimationFrame(tick);
}}
requestAnimationFrame(tick);
</script>
</body>
</html>"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def write_training_report(out_path: Path, summary: dict[str, Any]) -> Path:
    """Write a complete single-file HTML diagnostic report for a PPO training run."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_json = json.dumps(summary)
    sr_pct = summary["best_eval_sr"] * 100.0
    pill_cls = "good" if sr_pct >= 95.0 else ("warn" if sr_pct >= 50.0 else "bad")
    sim_exists = (out_path.parent / "simulation.html").exists() or bool(summary.get("simulation_html"))
    sim_btn = (
        '<a class="pill good" style="margin-left:8px;font-size:12px;vertical-align:middle" href="simulation.html">Open Simulation ▶</a>'
        if sim_exists
        else ""
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Rocket Car RL — {summary['level']} (seed {summary['seed']})</title>
<style>{_BASE_STYLE}</style>
</head>
<body>
  <h1>{summary['level']} <span class="pill {pill_cls}">Best Eval {sr_pct:.1f}%</span>{sim_btn}</h1>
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
document.getElementById('replays_list').innerHTML =
  (D.simulation_html ? `<div style="margin:0 0 8px"><a href="${{D.simulation_html}}"><b>▶ Interactive 3D Simulation (${{D.simulation_html}})</b></a></div>` : '') +
  ((D.replay_files || []).length
    ? D.replay_files.map(f => `<div style="margin:3px 0"><a href="${{f}}">${{f}}</a></div>`).join('')
    : '<span style="color:#8b98ae">No replays saved.</span>');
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

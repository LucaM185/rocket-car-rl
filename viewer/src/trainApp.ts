import "./train.css";
import { VIEWER_CONFIG } from "./config";
import type { ServerCatalog, TrainHistoryEntry, TrainStatusPacket } from "./manualFlight";
import type { WorldData } from "./types";

interface WaypointInfo {
  idx: number;
  pos: [number, number, number];
  kind: string;
  radius: number;
  module: string;
}

interface SwarmPacket {
  type: "train_swarm";
  n: number;
  x: number[];
  y: number[];
  z: number[];
  up_y: number[];
  suc: number[];
  hit: number[];
  wp: number[];
  below_pct: number;
  mean_up_y: number;
  mean_spd: number;
  mean_z: number;
}

interface FullTrainStatus extends TrainStatusPacket {
  t_sim_s?: number;
  t_inf_s?: number;
  t_upd_s?: number;
  wp_funnel?: { idx: number; module: string; kind: string; pct: number }[];
}

function chartSVG(
  series: { data: (number | null)[]; color: string; name: string }[],
  height = 110
): string {
  const w = 360;
  const h = height;
  const pad = 8;
  const flat: number[] = [];
  for (const s of series) {
    for (const v of s.data) {
      if (v !== null && Number.isFinite(v)) flat.push(v);
    }
  }
  if (flat.length < 2) {
    return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
      <line x1="0" y1="${h / 2}" x2="${w}" y2="${h / 2}" stroke="rgba(255,255,255,0.08)" stroke-dasharray="4 4"/>
    </svg>`;
  }
  let lo = Math.min(...flat);
  let hi = Math.max(...flat);
  if (hi - lo < 1e-5) {
    lo -= 1;
    hi += 1;
  }
  const zeroLine =
    lo < 0 && hi > 0
      ? (() => {
          const zy = h - pad - ((0 - lo) / (hi - lo)) * (h - pad * 2);
          return `<line x1="0" y1="${zy.toFixed(1)}" x2="${w}" y2="${zy.toFixed(1)}" stroke="rgba(255,255,255,0.16)" stroke-dasharray="4 4"/>`;
        })()
      : "";
  const lines = series
    .map((s) => {
      const n = s.data.length;
      if (n < 2) return "";
      const pts: string[] = [];
      for (let i = 0; i < n; i++) {
        const v = s.data[i];
        if (v === null || !Number.isFinite(v)) continue;
        const x = (i / Math.max(1, n - 1)) * w;
        const y = h - pad - ((v - lo) / (hi - lo)) * (h - pad * 2);
        pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      }
      if (pts.length < 2) return "";
      return `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" stroke-linejoin="round" points="${pts.join(" ")}"/>`;
    })
    .join("");
  return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
    ${zeroLine}
    <text x="4" y="12" fill="rgba(160,180,205,0.55)" font-size="9">${hi.toPrecision(3)}</text>
    <text x="4" y="${h - 3}" fill="rgba(160,180,205,0.55)" font-size="9">${lo.toPrecision(3)}</text>
    ${lines}
  </svg>`;
}

class TrainStudioApp {
  private ws: WebSocket | null = null;
  private catalog: ServerCatalog | null = null;
  private world: WorldData | null = null;
  private waypoints: WaypointInfo[] = [];
  private latestSwarm: SwarmPacket | null = null;
  private currentLevel = "level10_gauntlet";
  private weightValues: Record<string, number> = {};
  private trainState: FullTrainStatus["state"] = "idle";
  private wsTrainActive = false;
  private previewMode: "watch" | "fast" | "max" = "fast";

  private root: HTMLElement;
  private cvTop!: HTMLCanvasElement;
  private cvSide!: HTMLCanvasElement;

  constructor() {
    this.root = document.getElementById("train-app")!;
    this.renderShell();
    this.bindEvents();
    this.connect();
    // Poll /api/live_train every 1.5s so CLI `train.py` runs also stream live in real time!
    window.setInterval(() => void this.pollCliTrain(), 1500);
    void this.pollCliTrain();
  }

  private async pollCliTrain(): Promise<void> {
    if (document.hidden || this.wsTrainActive) return;
    try {
      const resp = await fetch("/api/live_train");
      const data = (await resp.json()) as FullTrainStatus & {
        updated_at?: number;
        world?: WorldData;
        waypoints?: WaypointInfo[];
        swarm?: SwarmPacket;
      };
      if (!data || data.state === "idle") return;
      // Only show as live training if updated within last 120s (or recently finished)
      const age = data.updated_at ? Date.now() / 1000 - data.updated_at : 0;
      if (data.state === "training" && age > 120) return;
      if (data.world) this.world = data.world;
      if (data.waypoints) this.waypoints = data.waypoints;
      if (data.swarm) this.latestSwarm = data.swarm;
      this.updateStatus(data);
      this.drawSwarm();
    } catch {
      // Ignore transient poll errors
    }
  }

  private renderShell(): void {
    this.root.innerHTML = `
      <div class="ts-shell">
        <header class="ts-topbar">
          <div class="ts-brand">
            <h1>Rocket Car RL · Training Studio</h1>
            <span class="ts-badge ts-idle" id="ts-badge">IDLE</span>
            <span class="ts-conn" id="ts-conn">Connecting…</span>
          </div>
          <div class="ts-top-actions">
            <button id="btn-start" class="primary">Start Training</button>
            <button id="btn-pause" disabled>Pause</button>
            <button id="btn-stop" class="danger" disabled>Stop</button>
            <button id="btn-save" disabled>Save Checkpoint</button>
            <button id="btn-reconnect">Reconnect</button>
            <a class="btn-link" style="background:rgba(73,182,255,0.16);border-color:rgba(73,182,255,0.45);color:#9ad8ff;" href="./runs.html" target="_blank" rel="noopener">Runs &amp; Gemma ↗</a>
            <a class="btn-link" href="./?live=1" target="_blank" rel="noopener">Open 3D Playground ↗</a>
          </div>
        </header>

        <main class="ts-main">
          <aside class="ts-sidebar">
            <section class="card">
              <h2>Course &amp; Preview</h2>
              <div class="field">
                <label>Level</label>
                <select id="p-level"></select>
                <p class="obj-text" id="p-obj"></p>
              </div>
              <div class="field" style="margin-top:10px;">
                <label>Swarm Stream Speed</label>
                <div class="seg" id="p-preview">
                  <button data-pm="watch">Watch</button>
                  <button data-pm="fast" class="active">Fast</button>
                  <button data-pm="max">Max Speed</button>
                </div>
              </div>
              <div class="checks">
                <label><input type="checkbox" id="p-curr" /> Curriculum</label>
                <label><input type="checkbox" id="p-rec" checked /> Recovery &amp; Stage Spawns</label>
              </div>
            </section>

            <section class="card">
              <h2>PPO Hyperparameters</h2>
              <div class="grid-2">
                <div class="field"><label>Train Cars (N)</label>
                  <select id="p-cars">
                    <option value="128">128</option>
                    <option value="256">256</option>
                    <option value="512" selected>512</option>
                    <option value="1024">1024</option>
                    <option value="2048">2048</option>
                  </select>
                </div>
                <div class="field"><label>Rollout Steps (T)</label>
                  <select id="p-rollout">
                    <option value="32">32</option>
                    <option value="64" selected>64</option>
                    <option value="128">128</option>
                  </select>
                </div>
                <div class="field"><label>Total Steps</label>
                  <select id="p-total">
                    <option value="524288">500k</option>
                    <option value="1048576">1M</option>
                    <option value="2097152">2M</option>
                    <option value="5242880" selected>5M</option>
                    <option value="10485760">10M</option>
                    <option value="20971520">20M</option>
                  </select>
                </div>
                <div class="field"><label>Device</label>
                  <select id="p-device">
                    <option value="mps" selected>MPS (GPU)</option>
                    <option value="cpu">CPU</option>
                  </select>
                </div>
                <div class="field"><label>Learning Rate</label><input id="p-lr" type="number" step="0.0001" value="0.0003" /></div>
                <div class="field"><label>Seed</label><input id="p-seed" type="number" step="1" value="42" /></div>
                <div class="field"><label>Gamma</label><input id="p-gamma" type="number" step="0.005" value="0.99" /></div>
                <div class="field"><label>GAE Lambda</label><input id="p-gae" type="number" step="0.01" value="0.95" /></div>
                <div class="field"><label>Clip Eps</label><input id="p-clip" type="number" step="0.05" value="0.2" /></div>
                <div class="field"><label>Entropy Coef</label><input id="p-ent" type="number" step="0.001" value="0.005" /></div>
                <div class="field"><label>VF Coef</label><input id="p-vf" type="number" step="0.1" value="0.5" /></div>
                <div class="field"><label>Target KL</label><input id="p-kl" type="number" step="0.005" value="0.03" /></div>
                <div class="field"><label>Epochs</label><input id="p-epochs" type="number" min="1" max="12" value="4" /></div>
                <div class="field"><label>Minibatch</label>
                  <select id="p-mb">
                    <option value="512">512</option>
                    <option value="1024">1024</option>
                    <option value="2048" selected>2048</option>
                    <option value="4096">4096</option>
                  </select>
                </div>
                <div class="field span-2"><label>Hidden Dim</label>
                  <select id="p-hidden">
                    <option value="128">128</option>
                    <option value="256" selected>256</option>
                    <option value="512">512</option>
                  </select>
                </div>
              </div>
            </section>

            <section class="card">
              <h2>Live Reward Weights <span style="font-weight:400;font-size:9.5px;">(updates mid-run)</span></h2>
              <div class="w-list" id="p-weights"></div>
            </section>
          </aside>

          <section class="ts-dash">
            <div class="err-banner hidden" id="ts-err"></div>

            <section class="card">
              <h2>Live Run Telemetry <span id="ts-run-dir" style="font-weight:400;color:var(--muted);"></span></h2>
              <div class="prog-bar"><i id="ts-prog"></i></div>
              <div class="kpis" id="ts-kpis">
                <div class="kpi"><label>Update</label><b>0 / 0</b></div>
                <div class="kpi"><label>Throughput</label><b>—</b></div>
                <div class="kpi"><label>Mean Return</label><b>—</b></div>
                <div class="kpi"><label>Best Eval SR</label><b>0.0%</b></div>
                <div class="kpi"><label>Mean Up Y</label><b>—</b></div>
                <div class="kpi"><label>Below Deck</label><b>—</b></div>
                <div class="kpi"><label>Sim / Inf / Upd</label><b style="font-size:12px;">—</b></div>
              </div>
            </section>

            <section class="card">
              <h2>Live Swarm Visualizer <span id="ts-swarm-meta" style="font-weight:400;color:var(--muted);">Waiting for training stream…</span></h2>
              <div class="swarm-grid">
                <div class="canvas-box">
                  <div class="canvas-head"><span>Top-Down Map (Z forward →, X lateral)</span><span>Course + Waypoints</span></div>
                  <canvas class="swarm-cv" id="cv-top" width="620" height="240"></canvas>
                </div>
                <div class="canvas-box">
                  <div class="canvas-head"><span>Side Elevation (Z forward →, Y height ↑)</span><span>Deck y=0 &amp; Recovery</span></div>
                  <canvas class="swarm-cv" id="cv-side" width="620" height="240"></canvas>
                </div>
              </div>
              <div class="legend">
                <span><i style="background:#3de39c"></i>Upright</span>
                <span><i style="background:#ffbe55"></i>Tilted</span>
                <span><i style="background:#ff5e5e"></i>Hull Hit / Inverted</span>
                <span><i style="background:#38d8ff"></i>Suction On</span>
                <span><i style="background:#ffffff"></i>Waypoint</span>
              </div>
            </section>

            <section class="card">
              <h2>Live Learning Curves</h2>
              <div class="charts-grid" id="ts-charts"></div>
            </section>

            <div class="grid-2">
              <section class="card">
                <h2>Reward Terms (last update)</h2>
                <div class="bars-list" id="ts-terms"><span style="color:var(--muted);">No updates yet</span></div>
              </section>
              <section class="card">
                <h2>Waypoint Funnel (Swarm Max Stage)</h2>
                <div class="bars-list" id="ts-funnel"><span style="color:var(--muted);">Start gauntlet training to see stage funnel</span></div>
              </section>
            </div>

            <section class="card">
              <h2>Saved Checkpoints <button id="btn-refresh-ckpts" style="padding:3px 8px;font-size:10px;">Refresh</button></h2>
              <div style="max-height:260px;overflow-y:auto;">
                <table class="ckpt-table">
                  <thead><tr><th>Checkpoint</th><th>Run</th><th>Actions</th></tr></thead>
                  <tbody id="ts-ckpts"><tr><td colspan="3" style="color:var(--muted);">Connecting…</td></tr></tbody>
                </table>
              </div>
            </section>
          </section>
        </main>
      </div>
    `;
    this.cvTop = this.root.querySelector("#cv-top")!;
    this.cvSide = this.root.querySelector("#cv-side")!;
  }

  private valNum(id: string, fallback: number): number {
    const el = this.root.querySelector<HTMLInputElement | HTMLSelectElement>(`#${id}`);
    const v = Number(el?.value);
    return Number.isFinite(v) ? v : fallback;
  }

  private bindEvents(): void {
    this.root.querySelector("#p-level")!.addEventListener("change", (e) => {
      this.currentLevel = (e.target as HTMLSelectElement).value;
      this.renderWeights();
    });

    this.root.querySelectorAll<HTMLButtonElement>("#p-preview button").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.previewMode = btn.dataset.pm as "watch" | "fast" | "max";
        this.root.querySelectorAll("#p-preview button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.send({ type: "set_preview_mode", preview_mode: this.previewMode });
      });
    });

    this.root.querySelector("#btn-start")!.addEventListener("click", () => {
      this.send({
        type: "start_train",
        level: this.currentLevel,
        num_cars: this.valNum("p-cars", 512),
        rollout_steps: this.valNum("p-rollout", 64),
        total_steps: this.valNum("p-total", 5242880),
        lr: this.valNum("p-lr", 3e-4),
        gamma: this.valNum("p-gamma", 0.99),
        gae_lambda: this.valNum("p-gae", 0.95),
        clip_eps: this.valNum("p-clip", 0.2),
        ent_coef: this.valNum("p-ent", 0.005),
        vf_coef: this.valNum("p-vf", 0.5),
        epochs: this.valNum("p-epochs", 4),
        minibatch_size: this.valNum("p-mb", 2048),
        target_kl: this.valNum("p-kl", 0.03),
        hidden_dim: this.valNum("p-hidden", 256),
        device: (this.root.querySelector("#p-device") as HTMLSelectElement).value,
        seed: this.valNum("p-seed", 42),
        curriculum: (this.root.querySelector("#p-curr") as HTMLInputElement).checked,
        recovery_spawns: (this.root.querySelector("#p-rec") as HTMLInputElement).checked,
        preview_mode: this.previewMode,
        reward_weights: { ...this.weightValues },
      });
    });

    this.root.querySelector("#btn-pause")!.addEventListener("click", () => {
      this.send({ type: this.trainState === "paused" ? "resume_train" : "pause_train" });
    });

    this.root.querySelector("#btn-stop")!.addEventListener("click", () => {
      this.send({ type: "stop_train" });
    });

    this.root.querySelector("#btn-save")!.addEventListener("click", () => {
      this.send({ type: "save_checkpoint" });
    });

    this.root.querySelector("#btn-reconnect")!.addEventListener("click", () => this.connect());
    this.root.querySelector("#btn-refresh-ckpts")!.addEventListener("click", () => {
      this.send({ type: "list_catalog" });
    });
  }

  private send(payload: Record<string, unknown>): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(payload));
    }
  }

  private connect(): void {
    if (this.ws) {
      try { this.ws.close(); } catch { /* noop */ }
    }
    const conn = this.root.querySelector("#ts-conn")!;
    conn.textContent = `Connecting to ${VIEWER_CONFIG.manualFlightWsUrl}…`;
    const ws = new WebSocket(VIEWER_CONFIG.manualFlightWsUrl);
    this.ws = ws;

    ws.onopen = () => {
      conn.textContent = `Connected (${VIEWER_CONFIG.manualFlightWsUrl})`;
      this.send({ type: "list_catalog" });
    };
    ws.onclose = () => {
      conn.textContent = "Disconnected — start live_server.py and click Reconnect";
    };
    ws.onerror = () => {
      conn.textContent = "WebSocket error — is live_server.py running?";
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(String(ev.data)) as Record<string, unknown>;
        if (msg.type === "init") {
          this.world = msg.world as WorldData;
          this.waypoints = (msg.waypoints as WaypointInfo[]) || [];
          if (msg.catalog) this.setCatalog(msg.catalog as ServerCatalog, String(msg.level || ""));
          this.drawSwarm();
        } else if (msg.type === "catalog" && msg.catalog) {
          this.setCatalog(msg.catalog as ServerCatalog);
        } else if (msg.type === "train_status") {
          const ts = msg as unknown as FullTrainStatus;
          this.wsTrainActive = ts.state === "training" || ts.state === "paused";
          if (ts.catalog) this.setCatalog(ts.catalog, ts.level);
          this.updateStatus(ts);
        } else if (msg.type === "train_swarm") {
          this.latestSwarm = msg as unknown as SwarmPacket;
          this.drawSwarm();
        }
      } catch {
        // Ignore malformed packets
      }
    };
  }

  private setCatalog(cat: ServerCatalog, activeLevel?: string): void {
    this.catalog = cat;
    const sel = this.root.querySelector<HTMLSelectElement>("#p-level")!;
    const lvls = Object.keys(cat.levels);
    if (lvls.length > 0 && sel.options.length !== lvls.length) {
      sel.innerHTML = lvls.map((n) => `<option value="${n}">${n}</option>`).join("");
      if (activeLevel && lvls.includes(activeLevel)) this.currentLevel = activeLevel;
      else if (lvls.includes(this.currentLevel)) sel.value = this.currentLevel;
      sel.value = this.currentLevel;
      this.renderWeights();
    }

    const tbody = this.root.querySelector("#ts-ckpts")!;
    if (cat.checkpoints.length === 0) {
      tbody.innerHTML = `<tr><td colspan="3" style="color:var(--muted);">No saved checkpoints yet</td></tr>`;
    } else {
      tbody.innerHTML = cat.checkpoints
        .map(
          (c) => `<tr>
            <td><b>${c.name}</b></td>
            <td style="color:var(--muted);">${c.run}</td>
            <td class="ckpt-actions">
              <a class="btn-link" href="./?live=1&checkpoint=${encodeURIComponent(c.path)}" target="_blank" rel="noopener">Open in 3D ↗</a>
            </td>
          </tr>`
        )
        .join("");
    }
  }

  private renderWeights(): void {
    if (!this.catalog) return;
    const spec = this.catalog.levels[this.currentLevel];
    if (!spec) return;
    this.root.querySelector("#p-obj")!.textContent = spec.objective;
    this.weightValues = {};
    const wrap = this.root.querySelector("#p-weights")!;
    wrap.innerHTML = Object.entries(spec.weights)
      .map(([k, wb]) => {
        this.weightValues[k] = wb.default;
        const step = wb.high - wb.low <= 0.2 ? 0.002 : wb.high - wb.low <= 2 ? 0.02 : 0.1;
        return `<div class="w-item">
          <div class="w-head"><span>${k}</span><b data-wv="${k}">${wb.default.toFixed(step < 0.01 ? 3 : 2)}</b></div>
          <input type="range" data-wk="${k}" min="${wb.low}" max="${wb.high}" step="${step}" value="${wb.default}" />
          <div class="w-desc">${wb.description}</div>
        </div>`;
      })
      .join("");
    wrap.querySelectorAll<HTMLInputElement>("input[data-wk]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const k = inp.dataset.wk!;
        const v = Number(inp.value);
        this.weightValues[k] = v;
        const b = wrap.querySelector<HTMLElement>(`b[data-wv="${k}"]`);
        if (b) b.textContent = Number(inp.step) < 0.01 ? v.toFixed(3) : v.toFixed(2);
        this.send({ type: "set_weights", weights: { [k]: v } });
      });
    });
  }

  private updateStatus(ts: FullTrainStatus): void {
    this.trainState = ts.state;
    const running = ts.state === "training" || ts.state === "paused";
    const badge = this.root.querySelector("#ts-badge")!;
    badge.textContent = ts.state.toUpperCase();
    badge.className = `ts-badge ts-${ts.state}`;

    (this.root.querySelector("#btn-pause") as HTMLButtonElement).disabled = !running;
    (this.root.querySelector("#btn-stop") as HTMLButtonElement).disabled = !running;
    (this.root.querySelector("#btn-save") as HTMLButtonElement).disabled = !running;
    this.root.querySelector("#btn-pause")!.textContent = ts.state === "paused" ? "Resume" : "Pause";
    this.root.querySelector("#btn-start")!.textContent = running ? "Restart Training" : "Start Training";
    this.root.querySelector("#ts-run-dir")!.textContent = ts.run_dir ?? "";

    const err = this.root.querySelector("#ts-err")!;
    if (ts.error) {
      err.textContent = ts.error;
      err.classList.remove("hidden");
    } else {
      err.classList.add("hidden");
    }

    const upd = ts.update ?? 0;
    const nUpd = ts.num_updates ?? 0;
    const pct = nUpd > 0 ? Math.min(100, (upd / nUpd) * 100) : ts.state === "done" ? 100 : 0;
    (this.root.querySelector("#ts-prog") as HTMLElement).style.width = `${pct.toFixed(1)}%`;

    const sw = this.latestSwarm;
    this.root.querySelector("#ts-kpis")!.innerHTML = `
      <div class="kpi"><label>Update</label><b>${upd} / ${nUpd}</b></div>
      <div class="kpi"><label>Throughput</label><b style="color:var(--amber)">${ts.sps ? Math.round(ts.sps).toLocaleString() : "—"} sps</b></div>
      <div class="kpi"><label>Mean Return</label><b style="color:var(--accent)">${ts.mean_return !== undefined ? ts.mean_return.toFixed(1) : "—"}</b></div>
      <div class="kpi"><label>Best Eval SR</label><b style="color:var(--green)">${((ts.best_eval_sr ?? 0) * 100).toFixed(1)}%</b></div>
      <div class="kpi"><label>Mean Up Y</label><b>${sw ? sw.mean_up_y.toFixed(3) : "—"}</b></div>
      <div class="kpi"><label>Below Deck</label><b style="color:${sw && sw.below_pct > 5 ? "var(--red)" : "var(--text)"}">${sw ? `${sw.below_pct.toFixed(1)}%` : "—"}</b></div>
      <div class="kpi"><label>Sim / Inf / Upd</label><b style="font-size:12px;">${(ts.t_sim_s ?? 0).toFixed(1)} / ${(ts.t_inf_s ?? 0).toFixed(1)} / ${(ts.t_upd_s ?? 0).toFixed(1)}s</b></div>
    `;

    const hist: TrainHistoryEntry[] = ts.history || [];
    this.root.querySelector("#ts-charts")!.innerHTML = `
      <div class="chart-box">
        <div class="chart-head"><span>Mean Return</span><b style="color:#49b6ff">${hist.length ? hist[hist.length - 1].mean_return.toFixed(1) : "—"}</b></div>
        ${chartSVG([{ data: hist.map((h) => h.mean_return), color: "#49b6ff", name: "return" }])}
      </div>
      <div class="chart-box">
        <div class="chart-head"><span>Success Rate % (eval green / train blue)</span><b style="color:#3de39c">${hist.length ? `${(hist[hist.length - 1].train_sr * 100).toFixed(1)}%` : "—"}</b></div>
        ${chartSVG([
          { data: hist.map((h) => h.train_sr * 100), color: "#49b6ff", name: "train_sr" },
          { data: hist.map((h) => (h.eval_sr !== null ? h.eval_sr * 100 : null)), color: "#3de39c", name: "eval_sr" },
        ])}
      </div>
      <div class="chart-box">
        <div class="chart-head"><span>Policy / Value Loss</span><b style="color:#ffbe55">${hist.length ? (hist[hist.length - 1].vf_loss ?? 0).toFixed(2) : "—"}</b></div>
        ${chartSVG([
          { data: hist.map((h) => h.pg_loss ?? 0), color: "#a78bfa", name: "pg" },
          { data: hist.map((h) => h.vf_loss ?? 0), color: "#ffbe55", name: "vf" },
        ])}
      </div>
      <div class="chart-box">
        <div class="chart-head"><span>Entropy &amp; Approx KL</span><b style="color:#f472b6">${hist.length ? (hist[hist.length - 1].entropy ?? 0).toFixed(2) : "—"}</b></div>
        ${chartSVG([
          { data: hist.map((h) => h.entropy ?? 0), color: "#f472b6", name: "ent" },
          { data: hist.map((h) => (h.kl ?? 0) * 100), color: "#ff6b6b", name: "kl*100" },
        ])}
      </div>
      <div class="chart-box">
        <div class="chart-head"><span>Throughput (SPS)</span><b style="color:#ffbe55">${hist.length ? Math.round(hist[hist.length - 1].sps).toLocaleString() : "—"}</b></div>
        ${chartSVG([{ data: hist.map((h) => h.sps), color: "#ffbe55", name: "sps" }])}
      </div>
    `;

    const terms = ts.reward_terms || (hist.length ? hist[hist.length - 1].reward_terms : undefined);
    if (terms && Object.keys(terms).length > 0) {
      const maxAbs = Math.max(0.05, ...Object.values(terms).map((v) => Math.abs(v)));
      this.root.querySelector("#ts-terms")!.innerHTML = Object.entries(terms)
        .map(([k, v]) => {
          const w = Math.min(100, (Math.abs(v) / maxAbs) * 100);
          const col = v >= 0 ? "#3de39c" : "#ff6b6b";
          return `<div class="bar-row"><span>${k}</span><div class="bar-track"><i style="width:${w.toFixed(1)}%;background:${col}"></i></div><b style="color:${col}">${v.toFixed(3)}</b></div>`;
        })
        .join("");
    }

    if (ts.wp_funnel && ts.wp_funnel.length > 0) {
      this.root.querySelector("#ts-funnel")!.innerHTML = ts.wp_funnel
        .map((w) => {
          return `<div class="bar-row"><span>WP${w.idx} ${w.module}</span><div class="bar-track"><i style="width:${w.pct}%;background:#49b6ff"></i></div><b>${w.pct.toFixed(1)}%</b></div>`;
        })
        .join("");
    }
  }

  private drawSwarm(): void {
    const sw = this.latestSwarm;
    const boxes = this.world?.boxes ?? [];
    if (sw) {
      this.root.querySelector("#ts-swarm-meta")!.textContent =
        `${sw.n} cars · mean z=${sw.mean_z.toFixed(1)}m · spd=${sw.mean_spd.toFixed(1)} m/s · up_y=${sw.mean_up_y.toFixed(2)} · below=${sw.below_pct.toFixed(1)}%`;
    }

    // Compute bounds from world geometry
    let zLo = -10, zHi = 30, xLo = -20, xHi = 20, yLo = -5, yHi = 14;
    for (const b of boxes) {
      const [cx, cy, cz] = b.center;
      const [hx, hy, hz] = b.half;
      zLo = Math.min(zLo, cz - hz);
      zHi = Math.max(zHi, cz + hz);
      xLo = Math.min(xLo, cx - hx);
      xHi = Math.max(xHi, cx + hx);
      yLo = Math.min(yLo, cy - hy);
      yHi = Math.max(yHi, cy + hy);
    }
    zLo -= 4; zHi += 4; xLo -= 4; xHi += 4; yLo = Math.min(-4, yLo - 2); yHi += 3;

    const map = (v: number, a: number, b: number, o0: number, o1: number) =>
      o0 + ((v - a) / Math.max(1e-4, b - a)) * (o1 - o0);

    // 1. Top-Down (Z, X)
    const ct = this.cvTop.getContext("2d")!;
    const tw = this.cvTop.width, th = this.cvTop.height;
    ct.fillStyle = "#05070c";
    ct.fillRect(0, 0, tw, th);
    for (const b of boxes) {
      const [cx, , cz] = b.center;
      const [hx, , hz] = b.half;
      const px0 = map(cz - hz, zLo, zHi, 10, tw - 10);
      const px1 = map(cz + hz, zLo, zHi, 10, tw - 10);
      const py0 = map(cx + hx, xLo, xHi, 10, th - 10);
      const py1 = map(cx - hx, xLo, xHi, 10, th - 10);
      ct.fillStyle = "rgba(70,95,130,0.22)";
      ct.strokeStyle = "rgba(255,105,105,0.35)";
      ct.fillRect(px0, py0, Math.max(1, px1 - px0), Math.max(1, py1 - py0));
      ct.strokeRect(px0, py0, Math.max(1, px1 - px0), Math.max(1, py1 - py0));
    }
    for (const wp of this.waypoints) {
      const px = map(wp.pos[2], zLo, zHi, 10, tw - 10);
      const py = map(wp.pos[0], xLo, xHi, 10, th - 10);
      ct.fillStyle = "#ffffff";
      ct.beginPath();
      ct.arc(px, py, 3, 0, Math.PI * 2);
      ct.fill();
    }
    if (sw) {
      for (let i = 0; i < sw.n; i++) {
        const px = map(sw.z[i], zLo, zHi, 10, tw - 10);
        const py = map(sw.x[i], xLo, xHi, 10, th - 10);
        ct.fillStyle = sw.suc[i] > 0.25 ? "#38d8ff" : sw.hit[i] > 0.5 || sw.up_y[i] < 0 ? "#ff5e5e" : sw.up_y[i] < 0.7 ? "#ffbe55" : "#3de39c";
        ct.beginPath();
        ct.arc(px, py, 2.8, 0, Math.PI * 2);
        ct.fill();
      }
    }

    // 2. Side Elevation (Z, Y)
    const cs = this.cvSide.getContext("2d")!;
    const swW = this.cvSide.width, swH = this.cvSide.height;
    cs.fillStyle = "#05070c";
    cs.fillRect(0, 0, swW, swH);
    // y=0 reference line
    const y0 = map(0, yLo, yHi, swH - 12, 12);
    cs.strokeStyle = "rgba(255,255,255,0.16)";
    cs.setLineDash([4, 4]);
    cs.beginPath(); cs.moveTo(0, y0); cs.lineTo(swW, y0); cs.stroke();
    cs.setLineDash([]);
    for (const b of boxes) {
      const [, cy, cz] = b.center;
      const [, hy, hz] = b.half;
      const px0 = map(cz - hz, zLo, zHi, 10, swW - 10);
      const px1 = map(cz + hz, zLo, zHi, 10, swW - 10);
      const pyTop = map(cy + hy, yLo, yHi, swH - 12, 12);
      const pyBot = map(cy - hy, yLo, yHi, swH - 12, 12);
      cs.fillStyle = "rgba(70,95,130,0.34)";
      cs.strokeStyle = "rgba(255,105,105,0.4)";
      cs.fillRect(px0, pyTop, Math.max(1, px1 - px0), Math.max(2, pyBot - pyTop));
      cs.strokeRect(px0, pyTop, Math.max(1, px1 - px0), Math.max(2, pyBot - pyTop));
    }
    for (const wp of this.waypoints) {
      const px = map(wp.pos[2], zLo, zHi, 10, swW - 10);
      const py = map(wp.pos[1], yLo, yHi, swH - 12, 12);
      cs.fillStyle = "#ffffff";
      cs.beginPath();
      cs.arc(px, py, 3, 0, Math.PI * 2);
      cs.fill();
    }
    if (sw) {
      for (let i = 0; i < sw.n; i++) {
        const px = map(sw.z[i], zLo, zHi, 10, swW - 10);
        const py = map(sw.y[i], yLo, yHi, swH - 12, 12);
        cs.fillStyle = sw.suc[i] > 0.25 ? "#38d8ff" : sw.hit[i] > 0.5 || sw.up_y[i] < 0 ? "#ff5e5e" : sw.up_y[i] < 0.7 ? "#ffbe55" : "#3de39c";
        cs.beginPath();
        cs.arc(px, py, 2.8, 0, Math.PI * 2);
        cs.fill();
      }
    }
  }
}

new TrainStudioApp();

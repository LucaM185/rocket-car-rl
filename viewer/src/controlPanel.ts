import type { ServerCatalog, TrainHistoryEntry, TrainStatusPacket } from "./manualFlight";

export interface ControlPanelCallbacks {
  onSend: (payload: Record<string, unknown>) => void;
  onEnsureLive: () => void;
}

function sparkSVG(values: number[], color: string, label: string, fmt: (v: number) => string): string {
  const w = 256;
  const h = 44;
  if (values.length < 2) {
    const cur = values.length === 1 ? fmt(values[0]) : "—";
    return `
      <div class="tp-chart">
        <div class="tp-chart-head"><span>${label}</span><b>${cur}</b></div>
        <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
          <line x1="0" y1="${h / 2}" x2="${w}" y2="${h / 2}" stroke="rgba(255,255,255,0.08)" stroke-dasharray="3 3"/>
        </svg>
      </div>`;
  }
  let lo = Math.min(...values);
  let hi = Math.max(...values);
  if (hi - lo < 1e-4) {
    lo -= 1;
    hi += 1;
  }
  const pad = 4;
  const pts = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = h - pad - ((v - lo) / (hi - lo)) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  const last = values[values.length - 1];
  const zeroY = lo < 0 && hi > 0 ? h - pad - ((0 - lo) / (hi - lo)) * (h - pad * 2) : null;
  return `
    <div class="tp-chart">
      <div class="tp-chart-head"><span>${label}</span><b style="color:${color}">${fmt(last)}</b></div>
      <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
        ${zeroY !== null ? `<line x1="0" y1="${zeroY.toFixed(1)}" x2="${w}" y2="${zeroY.toFixed(1)}" stroke="rgba(255,255,255,0.14)" stroke-dasharray="3 3"/>` : ""}
        <polyline fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" points="${pts}"/>
      </svg>
    </div>`;
}

/**
 * Web UI Control Center for Live Training & Simulation:
 *   - Start / Pause / Resume / Stop / Save training right from the browser
 *   - Switch levels, tune hyperparams, adjust live reward-weight sliders mid-run
 *   - Watch live training curves (Return, SR, SPS) & reward term breakdown
 *   - Load any saved checkpoint into 50-car live simulation
 */
export class TrainingControlPanel {
  public readonly el: HTMLElement;
  private readonly cb: ControlPanelCallbacks;
  private catalog: ServerCatalog | null = null;
  private currentLevel = "level10_gauntlet";
  private trainState: TrainStatusPacket["state"] = "idle";
  private weightValues: Record<string, number> = {};
  private previewMode: "watch" | "fast" | "max" = "watch";

  private elBadge!: HTMLElement;
  private elProgress!: HTMLElement;
  private elProgText!: HTMLElement;
  private elLevel!: HTMLSelectElement;
  private elCars!: HTMLSelectElement;
  private elSteps!: HTMLSelectElement;
  private elLr!: HTMLInputElement;
  private elDevice!: HTMLSelectElement;
  private elCurr!: HTMLInputElement;
  private elRecovery!: HTMLInputElement;
  private elWeights!: HTMLElement;
  private elCkpt!: HTMLSelectElement;
  private elCharts!: HTMLElement;
  private elTerms!: HTMLElement;
  private elErr!: HTMLElement;
  private elPauseBtn!: HTMLButtonElement;
  private elStartBtn!: HTMLButtonElement;
  private elStopBtn!: HTMLButtonElement;
  private elSaveBtn!: HTMLButtonElement;

  constructor(cb: ControlPanelCallbacks) {
    this.cb = cb;
    this.el = document.createElement("div");
    this.el.id = "train-panel";
    this.el.className = "hud-panel tp-panel hidden";
    this.el.innerHTML = `
      <div class="tp-header">
        <span>TRAINING &amp; CONTROL</span>
        <span class="tp-badge tp-idle" id="tp-badge">IDLE</span>
      </div>

      <div class="tp-prog-wrap">
        <div class="tp-prog-bar"><i id="tp-prog-fill"></i></div>
        <div class="tp-prog-text" id="tp-prog-text">Ready — pick a level and Start Train or Load Checkpoint</div>
      </div>
      <div class="tp-err hidden" id="tp-err"></div>

      <div class="tp-actions">
        <button id="tp-start" class="tp-primary">Start Train</button>
        <button id="tp-pause" disabled>Pause</button>
        <button id="tp-stop" disabled>Stop</button>
        <button id="tp-save" disabled>Save</button>
      </div>

      <div class="tp-section">
        <label>Preview Speed</label>
        <div class="btn-group tp-preview" id="tp-preview">
          <button data-pm="watch" class="active">Watch</button>
          <button data-pm="fast">Fast</button>
          <button data-pm="max">Max Speed</button>
        </div>
      </div>

      <div class="tp-grid">
        <div class="tp-field tp-span2">
          <label>Level</label>
          <select id="tp-level"></select>
        </div>
        <div class="tp-field">
          <label>Train Cars</label>
          <select id="tp-cars">
            <option value="128">128</option>
            <option value="256">256</option>
            <option value="512" selected>512</option>
            <option value="1024">1024</option>
          </select>
        </div>
        <div class="tp-field">
          <label>Total Steps</label>
          <select id="tp-steps">
            <option value="524288">500k</option>
            <option value="1048576">1M</option>
            <option value="2097152" selected>2M</option>
            <option value="5242880">5M</option>
            <option value="10485760">10M</option>
          </select>
        </div>
        <div class="tp-field">
          <label>LR</label>
          <input id="tp-lr" type="number" step="0.0001" min="0.00001" max="0.01" value="0.0003" />
        </div>
        <div class="tp-field">
          <label>Device</label>
          <select id="tp-device">
            <option value="mps" selected>MPS (GPU)</option>
            <option value="cpu">CPU</option>
          </select>
        </div>
      </div>

      <div class="tp-checks">
        <label><input id="tp-curr" type="checkbox" /> Curriculum</label>
        <label><input id="tp-rec" type="checkbox" checked /> Recovery Spawns</label>
      </div>

      <div class="tp-section">
        <label>Live Reward Weights</label>
        <div id="tp-weights" class="tp-weights"></div>
      </div>

      <div class="tp-section">
        <label>Checkpoints (Sim Mode)</label>
        <div class="tp-ckpt-row">
          <select id="tp-ckpt"></select>
          <button id="tp-load-ckpt">Load</button>
        </div>
      </div>

      <div class="tp-section">
        <label>Live Curves</label>
        <div id="tp-charts"></div>
      </div>

      <div class="tp-section">
        <label>Reward Terms (last update)</label>
        <div id="tp-terms" class="tp-terms"><span class="muted">No updates yet</span></div>
      </div>
    `;

    this.elBadge = this.el.querySelector("#tp-badge")!;
    this.elProgress = this.el.querySelector("#tp-prog-fill")!;
    this.elProgText = this.el.querySelector("#tp-prog-text")!;
    this.elLevel = this.el.querySelector("#tp-level")!;
    this.elCars = this.el.querySelector("#tp-cars")!;
    this.elSteps = this.el.querySelector("#tp-steps")!;
    this.elLr = this.el.querySelector("#tp-lr")!;
    this.elDevice = this.el.querySelector("#tp-device")!;
    this.elCurr = this.el.querySelector("#tp-curr")!;
    this.elRecovery = this.el.querySelector("#tp-rec")!;
    this.elWeights = this.el.querySelector("#tp-weights")!;
    this.elCkpt = this.el.querySelector("#tp-ckpt")!;
    this.elCharts = this.el.querySelector("#tp-charts")!;
    this.elTerms = this.el.querySelector("#tp-terms")!;
    this.elErr = this.el.querySelector("#tp-err")!;
    this.elStartBtn = this.el.querySelector("#tp-start")!;
    this.elPauseBtn = this.el.querySelector("#tp-pause")!;
    this.elStopBtn = this.el.querySelector("#tp-stop")!;
    this.elSaveBtn = this.el.querySelector("#tp-save")!;

    this.elLevel.addEventListener("change", () => {
      this.currentLevel = this.elLevel.value;
      this.renderWeightSliders();
    });

    this.el.querySelectorAll<HTMLButtonElement>("#tp-preview button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pm = btn.dataset.pm as "watch" | "fast" | "max";
        this.previewMode = pm;
        this.el.querySelectorAll("#tp-preview button").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.cb.onSend({ type: "set_preview_mode", preview_mode: pm });
      });
    });

    this.elStartBtn.addEventListener("click", () => {
      this.cb.onEnsureLive();
      this.cb.onSend({
        type: "start_train",
        level: this.elLevel.value || this.currentLevel,
        num_cars: Number(this.elCars.value),
        total_steps: Number(this.elSteps.value),
        lr: Number(this.elLr.value) || 3e-4,
        device: this.elDevice.value,
        curriculum: this.elCurr.checked,
        recovery_spawns: this.elRecovery.checked,
        preview_mode: this.previewMode,
        reward_weights: { ...this.weightValues },
      });
    });

    this.elPauseBtn.addEventListener("click", () => {
      if (this.trainState === "paused") {
        this.cb.onSend({ type: "resume_train" });
      } else {
        this.cb.onSend({ type: "pause_train" });
      }
    });

    this.elStopBtn.addEventListener("click", () => {
      this.cb.onSend({ type: "stop_train" });
    });

    this.elSaveBtn.addEventListener("click", () => {
      this.cb.onSend({ type: "save_checkpoint" });
    });

    this.el.querySelector("#tp-load-ckpt")!.addEventListener("click", () => {
      this.cb.onEnsureLive();
      const ckpt = this.elCkpt.value;
      this.cb.onSend({
        type: "start_sim",
        checkpoint: ckpt,
        num_cars: 50,
      });
    });
  }

  public setVisible(show: boolean): void {
    this.el.classList.toggle("hidden", !show);
  }

  public isVisible(): boolean {
    return !this.el.classList.contains("hidden");
  }

  public setCatalog(cat: ServerCatalog, activeLevel?: string): void {
    this.catalog = cat;
    const prevLvl = activeLevel || this.elLevel.value || this.currentLevel;
    const lvlNames = Object.keys(cat.levels);
    if (lvlNames.length > 0) {
      this.elLevel.innerHTML = lvlNames
        .map((n) => `<option value="${n}">${n}</option>`)
        .join("");
      this.currentLevel = lvlNames.includes(prevLvl) ? prevLvl : lvlNames[0];
      this.elLevel.value = this.currentLevel;
      this.renderWeightSliders();
    }
    const prevCkpt = this.elCkpt.value;
    this.elCkpt.innerHTML =
      cat.checkpoints.length > 0
        ? cat.checkpoints.map((c) => `<option value="${c.path}">${c.label}</option>`).join("")
        : `<option value="">No checkpoints</option>`;
    if (prevCkpt && cat.checkpoints.some((c) => c.path === prevCkpt)) {
      this.elCkpt.value = prevCkpt;
    }
  }

  private renderWeightSliders(): void {
    if (!this.catalog) return;
    const spec = this.catalog.levels[this.currentLevel];
    if (!spec) return;
    this.weightValues = {};
    const entries = Object.entries(spec.weights);
    this.elWeights.innerHTML = entries
      .map(([k, wb]) => {
        this.weightValues[k] = wb.default;
        const step = wb.high - wb.low <= 0.2 ? 0.002 : wb.high - wb.low <= 2 ? 0.02 : 0.1;
        return `
          <div class="tp-wrow" title="${wb.description}">
            <span>${k}</span>
            <input type="range" data-wk="${k}" min="${wb.low}" max="${wb.high}" step="${step}" value="${wb.default}" />
            <b data-wv="${k}">${wb.default.toFixed(step < 0.01 ? 3 : 2)}</b>
          </div>`;
      })
      .join("");

    this.elWeights.querySelectorAll<HTMLInputElement>("input[data-wk]").forEach((inp) => {
      inp.addEventListener("input", () => {
        const k = inp.dataset.wk!;
        const v = Number(inp.value);
        this.weightValues[k] = v;
        const out = this.elWeights.querySelector<HTMLElement>(`b[data-wv="${k}"]`);
        if (out) out.textContent = Number(inp.step) < 0.01 ? v.toFixed(3) : v.toFixed(2);
        this.cb.onSend({ type: "set_weights", weights: { [k]: v } });
      });
    });
  }

  public updateStatus(pkt: TrainStatusPacket): void {
    this.trainState = pkt.state;
    const running = pkt.state === "training" || pkt.state === "paused";
    this.elBadge.textContent = pkt.state.toUpperCase();
    this.elBadge.className = `tp-badge tp-${pkt.state}`;
    this.elPauseBtn.disabled = !running;
    this.elStopBtn.disabled = !running;
    this.elSaveBtn.disabled = !running;
    this.elPauseBtn.textContent = pkt.state === "paused" ? "Resume" : "Pause";
    this.elStartBtn.textContent = running ? "Restart" : "Start Train";

    if (pkt.error) {
      this.elErr.textContent = pkt.error;
      this.elErr.classList.remove("hidden");
    } else {
      this.elErr.classList.add("hidden");
    }

    const upd = pkt.update ?? 0;
    const nUpd = pkt.num_updates ?? 0;
    const pct = nUpd > 0 ? Math.min(100, (upd / nUpd) * 100) : pkt.state === "done" ? 100 : 0;
    this.elProgress.style.width = `${pct.toFixed(1)}%`;

    if (running || pkt.state === "done") {
      const sps = pkt.sps ? `${Math.round(pkt.sps).toLocaleString()} sps` : "";
      const ret = pkt.mean_return !== undefined ? `ret ${pkt.mean_return.toFixed(1)}` : "";
      const sr = pkt.best_eval_sr !== undefined ? `best ${(pkt.best_eval_sr * 100).toFixed(1)}%` : "";
      this.elProgText.textContent =
        [nUpd ? `upd ${upd}/${nUpd}` : pkt.state, sps, ret, sr].filter(Boolean).join(" · ") || "Running…";
    } else {
      this.elProgText.textContent = "Ready — pick a level and Start Train or Load Checkpoint";
    }

    const hist: TrainHistoryEntry[] = pkt.history || [];
    const rets = hist.map((h) => h.mean_return);
    const srs = hist.map((h) => (h.eval_sr !== null && h.eval_sr !== undefined ? h.eval_sr * 100 : h.train_sr * 100));
    const spsArr = hist.map((h) => h.sps);
    this.elCharts.innerHTML =
      sparkSVG(rets, "#58c4ff", "Mean Return", (v) => v.toFixed(1)) +
      sparkSVG(srs, "#3de39c", "Success Rate (%)", (v) => `${v.toFixed(1)}%`) +
      sparkSVG(spsArr, "#ffbe55", "Throughput (sps)", (v) => Math.round(v).toLocaleString());

    const terms = pkt.reward_terms || (hist.length > 0 ? hist[hist.length - 1].reward_terms : undefined);
    if (terms && Object.keys(terms).length > 0) {
      this.elTerms.innerHTML = Object.entries(terms)
        .map(
          ([k, v]) =>
            `<div class="term"><span>${k}</span><span style="color:${v >= 0 ? "#8de7ba" : "#ff9b9b"}">${v.toFixed(3)}</span></div>`
        )
        .join("");
    }
  }
}

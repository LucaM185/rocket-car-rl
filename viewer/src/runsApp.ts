import "./train.css";

interface HistPt {
  update?: number;
  mean_return?: number;
  eval_sr?: number | null;
  train_sr?: number;
}

interface TrainRun {
  id: string;
  level: string;
  seed: number;
  device: string;
  total_steps: number;
  elapsed_s: number;
  sps: number;
  best_eval_sr: number;
  final_eval_sr: number;
  mean_return: number;
  reward_weights: Record<string, number>;
  history: HistPt[];
  report_url: string | null;
  sim_url: string | null;
  outcome_map_url: string | null;
  checkpoint: string | null;
  replays: string[];
}

interface RoundLog {
  round: number;
  used_vision?: boolean;
  llm_s?: number;
  invalid_json?: number;
  gemma_best_sr: number;
  gemma_best_ret?: number;
  gemma_best_reason?: string;
  gemma_best_image?: string;
  gemma_best_replay?: string;
  gemma_best_weights: Record<string, number>;
  gemma_weight_diff?: Record<string, number>;
  random_best_sr: number;
  random_best_ret?: number;
  random_best_image?: string;
  clusters?: { count: number; summary: string }[];
}

interface TuneEntry {
  source: string;
  round: number;
  stage: string;
  candidate: number;
  eval_sr: number;
  mean_return?: number;
  reason?: string;
  weights: Record<string, number>;
  weight_diff?: Record<string, number>;
  run_name?: string;
  report_rel?: string;
  sim_rel?: string;
  image_rel?: string;
  replay_rel?: string;
  ckpt_rel?: string;
}

interface TuneRun {
  id: string;
  level: string;
  model_name: string;
  objective_text: string;
  rounds: number;
  total_candidates: number;
  elapsed_s: number;
  invalid_json_count: number;
  gemma_best_sr: number;
  random_best_sr: number;
  verdict: string;
  default_weights: Record<string, number>;
  gemma_best_weights: Record<string, number>;
  gemma_curve: { round: number; budget_steps: number; best_sr: number; best_ret?: number }[];
  random_curve: { round: number; budget_steps: number; best_sr: number; best_ret?: number }[];
  round_logs?: RoundLog[];
  all_entries?: TuneEntry[];
  report_url: string | null;
}

function miniSpark(vals: number[], color: string, h = 52): string {
  const w = 260;
  if (vals.length < 2) {
    return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:${h}px;display:block;"><line x1="0" y1="${h / 2}" x2="${w}" y2="${h / 2}" stroke="rgba(255,255,255,0.08)" stroke-dasharray="3 3"/></svg>`;
  }
  let lo = Math.min(...vals);
  let hi = Math.max(...vals);
  if (hi - lo < 1e-4) {
    lo -= 1;
    hi += 1;
  }
  const pad = 4;
  const pts = vals
    .map((v, i) => {
      const x = (i / (vals.length - 1)) * w;
      const y = h - pad - ((v - lo) / (hi - lo)) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:${h}px;display:block;"><polyline fill="none" stroke="${color}" stroke-width="2" points="${pts}"/></svg>`;
}

function dualCurveSVG(
  gVals: number[],
  rVals: number[],
  label: string,
  fmt: (v: number) => string
): string {
  const w = 420;
  const h = 110;
  const pad = 10;
  const all = [...gVals, ...rVals].filter(Number.isFinite);
  if (all.length === 0) return "";
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  if (hi - lo < 1e-4) {
    lo -= 1;
    hi += 1;
  }
  const line = (arr: number[], col: string) => {
    if (arr.length === 1) {
      const y = h - pad - ((arr[0] - lo) / (hi - lo)) * (h - pad * 2);
      return `<circle cx="${w / 2}" cy="${y.toFixed(1)}" r="4" fill="${col}"/>`;
    }
    const pts = arr
      .map((v, i) => {
        const x = pad + (i / (arr.length - 1)) * (w - pad * 2);
        const y = h - pad - ((v - lo) / (hi - lo)) * (h - pad * 2);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
    return `<polyline fill="none" stroke="${col}" stroke-width="2.5" points="${pts}"/>`;
  };
  return `<div class="chart-box">
    <div class="chart-head">
      <span>${label} (<span style="color:#3de39c">Gemma</span> vs <span style="color:#ffbe55">Random</span>)</span>
      <b>${fmt(gVals[gVals.length - 1] ?? 0)} / ${fmt(rVals[rVals.length - 1] ?? 0)}</b>
    </div>
    <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
      <text x="6" y="12" fill="rgba(160,180,205,0.6)" font-size="9">${fmt(hi)}</text>
      <text x="6" y="${h - 4}" fill="rgba(160,180,205,0.6)" font-size="9">${fmt(lo)}</text>
      ${line(rVals, "#ffbe55")}
      ${line(gVals, "#3de39c")}
    </svg>
  </div>`;
}

function diffChips(diff: Record<string, number> | undefined, weights: Record<string, number>): string {
  const keys = Object.keys(weights);
  return keys
    .map((k) => {
      const d = diff ? diff[k] ?? 0 : 0;
      const col = Math.abs(d) < 1e-3 ? "#9db0c9" : d > 0 ? "#4ff0ad" : "#ff9b9b";
      const sign = d > 1e-3 ? `+${d.toFixed(2)}` : d < -1e-3 ? d.toFixed(2) : "0";
      return `<span style="display:inline-block;padding:2px 7px;margin:2px;border-radius:999px;background:rgba(255,255,255,0.06);border:1px solid rgba(255,255,255,0.09);font-size:10.5px;">
        <b>${k}</b>: ${weights[k].toFixed(2)} <span style="color:${col}">(${sign})</span>
      </span>`;
    })
    .join("");
}

class RunsExplorerApp {
  private root: HTMLElement;
  private training: TrainRun[] = [];
  private tuning: TuneRun[] = [];
  private filterLevel = "all";

  constructor() {
    this.root = document.getElementById("runs-app")!;
    void this.load();
  }

  private async load(): Promise<void> {
    this.root.innerHTML = `<div class="ts-shell"><header class="ts-topbar"><div class="ts-brand"><h1>Rocket Car RL · Runs &amp; Gemma Explorer</h1></div><div class="ts-top-actions"><a class="btn-link" href="./train.html">Training Studio ↗</a><a class="btn-link" href="./?live=1">3D Playground ↗</a></div></header><main style="padding:28px;color:#8aa0ba;">Loading runs from /api/runs…</main></div>`;
    try {
      const resp = await fetch("/api/runs");
      const data = (await resp.json()) as { training: TrainRun[]; tuning: TuneRun[] };
      this.training = data.training || [];
      this.tuning = data.tuning || [];
      this.render();
    } catch (err) {
      this.root.innerHTML = `<div style="padding:32px;color:#ff9b9b;">Failed to load runs: ${String(err)}</div>`;
    }
  }

  private render(): void {
    const levels = Array.from(new Set(this.training.map((r) => r.level))).sort();
    const filtered = this.filterLevel === "all" ? this.training : this.training.filter((r) => r.level === this.filterLevel);

    const tuneHtml =
      this.tuning.length === 0
        ? `<div class="card" style="color:var(--muted);">No Gemma reward-tuning runs found yet.</div>`
        : this.tuning
            .map((t) => {
              const gSr = t.gemma_curve.map((c) => c.best_sr * 100);
              const rSr = t.random_curve.map((c) => c.best_sr * 100);
              const gRet = t.gemma_curve.map((c) => c.best_ret ?? 0);
              const rRet = t.random_curve.map((c) => c.best_ret ?? 0);
              const rounds = t.round_logs ?? [];
              const entries = (t.all_entries ?? []).slice().sort((a, b) => b.eval_sr - a.eval_sr || (b.mean_return ?? 0) - (a.mean_return ?? 0));

              const roundsHtml =
                rounds.length === 0
                  ? `<p style="color:var(--muted);font-size:11.5px;">Legacy summary (no per-round images saved — run the updated multimodal tuner to see Gemma's visual diagnostics &amp; diffs here).</p>`
                  : rounds
                      .map(
                        (r) => `<div style="display:grid;grid-template-columns:380px 1fr;gap:14px;padding:12px;border-radius:10px;background:var(--panel-alt);border:1px solid rgba(255,255,255,0.07);margin-top:10px;">
                          <div>
                            ${
                              r.gemma_best_image
                                ? `<img src="/runs/${t.id}/${r.gemma_best_image}" style="width:100%;border-radius:7px;border:1px solid rgba(255,255,255,0.12);display:block;" />`
                                : `<div style="height:140px;display:grid;place-items:center;background:#070b12;border-radius:7px;color:var(--muted);">No outcome map</div>`
                            }
                            <div style="font-size:10px;color:var(--muted);margin-top:5px;">
                              Vision: <b style="color:${r.used_vision ? "#4ff0ad" : "#9db0c9"}">${r.used_vision ? "ON (image sent to Gemma)" : "Round 1 (initial)"}</b> · LLM: ${r.llm_s ?? 0}s · Invalid: ${r.invalid_json ?? 0}
                            </div>
                          </div>
                          <div>
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                              <b style="font-size:13px;">Round ${r.round}</b>
                              <span style="font-size:11.5px;">
                                <b style="color:#3de39c">Gemma ${(r.gemma_best_sr * 100).toFixed(1)}%</b> (ret ${(r.gemma_best_ret ?? 0).toFixed(1)})
                                vs
                                <b style="color:#ffbe55">Random ${(r.random_best_sr * 100).toFixed(1)}%</b> (ret ${(r.random_best_ret ?? 0).toFixed(1)})
                              </span>
                            </div>
                            <div style="font-size:11.5px;color:#d6e5f8;margin-bottom:6px;">
                              <b>Gemma's note:</b> ${r.gemma_best_reason || "—"}
                            </div>
                            <div style="margin-bottom:8px;">${diffChips(r.gemma_weight_diff, r.gemma_best_weights)}</div>
                            ${
                              r.clusters && r.clusters.length
                                ? `<div style="font-size:10.5px;color:var(--muted);line-height:1.45;">
                                    ${r.clusters.slice(0, 3).map((c) => `• <b>${c.count}×</b> ${c.summary}`).join("<br/>")}
                                  </div>`
                                : ""
                            }
                          </div>
                        </div>`
                      )
                      .join("");

              const candTable =
                entries.length === 0
                  ? ""
                  : `<div style="margin-top:12px;max-height:240px;overflow-y:auto;">
                      <table class="ckpt-table">
                        <thead><tr><th>Source</th><th>R/Stage/C</th><th>Eval SR</th><th>Return</th><th>Gemma Reason</th><th>Links</th></tr></thead>
                        <tbody>
                          ${entries
                            .slice(0, 24)
                            .map(
                              (e) => `<tr>
                                <td><b style="color:${e.source === "gemma" ? "#3de39c" : "#ffbe55"}">${e.source}</b></td>
                                <td>R${e.round} ${e.stage} C${e.candidate}</td>
                                <td>${(e.eval_sr * 100).toFixed(1)}%</td>
                                <td>${(e.mean_return ?? 0).toFixed(1)}</td>
                                <td style="max-width:260px;color:#b8c7dc;font-size:10.5px;">${e.reason || "—"}</td>
                                <td class="ckpt-actions">
                                  ${e.ckpt_rel ? `<a class="btn-link" href="./?live=1&checkpoint=${encodeURIComponent(`runs/${t.id}/${e.ckpt_rel}`)}" target="_blank">3D ↗</a>` : ""}
                                  ${e.sim_rel ? `<a class="btn-link" style="background:rgba(73,182,255,0.14);border-color:rgba(73,182,255,0.4);color:#8dd1ff;" href="/runs/${t.id}/${e.sim_rel}" target="_blank">Replay ↗</a>` : ""}
                                  ${e.report_rel ? `<a class="btn-link" style="background:rgba(255,255,255,0.06);border-color:rgba(255,255,255,0.18);color:#d6e2f2;" href="/runs/${t.id}/${e.report_rel}" target="_blank">Report</a>` : ""}
                                </td>
                              </tr>`
                            )
                            .join("")}
                        </tbody>
                      </table>
                    </div>`;

              return `<section class="card" style="margin-bottom:16px;">
                <h2>
                  <span>${t.id} · ${t.level} (${t.model_name})</span>
                  <span style="display:flex;gap:8px;align-items:center;">
                    <span class="ts-badge ${t.gemma_best_sr > t.random_best_sr ? "ts-training" : "ts-done"}">${t.verdict}</span>
                    ${t.report_url ? `<a class="btn-link" href="${t.report_url}" target="_blank" style="padding:3px 9px;font-size:10.5px;">Morning Report ↗</a>` : ""}
                  </span>
                </h2>
                <div class="kpis" style="margin-bottom:12px;">
                  <div class="kpi"><label>Gemma Best SR</label><b style="color:#3de39c">${(t.gemma_best_sr * 100).toFixed(1)}%</b></div>
                  <div class="kpi"><label>Random Best SR</label><b style="color:#ffbe55">${(t.random_best_sr * 100).toFixed(1)}%</b></div>
                  <div class="kpi"><label>Candidates</label><b>${t.total_candidates}</b></div>
                  <div class="kpi"><label>Invalid JSON</label><b>${t.invalid_json_count}</b></div>
                  <div class="kpi"><label>Elapsed</label><b>${(t.elapsed_s / 60).toFixed(1)} min</b></div>
                </div>
                <div class="grid-2">
                  ${dualCurveSVG(gSr, rSr, "Best Eval SR (%)", (v) => `${v.toFixed(1)}%`)}
                  ${dualCurveSVG(gRet, rRet, "Best Mean Return", (v) => v.toFixed(1))}
                </div>
                ${roundsHtml}
                ${candTable}
              </section>`;
            })
            .join("");

    const trainCards = filtered
      .map((r) => {
        const rets = r.history.map((h) => h.mean_return ?? 0);
        return `<section class="card" style="display:flex;flex-direction:column;gap:8px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <div>
              <b style="font-size:13px;">${r.id}</b>
              <div style="font-size:10.5px;color:var(--muted);">${r.level} · ${r.device} · ${(r.total_steps / 1e6).toFixed(2)}M steps · ${Math.round(r.sps).toLocaleString()} sps</div>
            </div>
            <span class="ts-badge ${r.best_eval_sr >= 0.8 ? "ts-training" : r.best_eval_sr > 0 ? "ts-done" : "ts-idle"}">
              ${(r.best_eval_sr * 100).toFixed(1)}% SR
            </span>
          </div>
          ${
            r.outcome_map_url
              ? `<img src="${r.outcome_map_url}" style="width:100%;border-radius:7px;border:1px solid rgba(255,255,255,0.1);" />`
              : `<div style="background:var(--panel-alt);border-radius:7px;padding:6px;">${miniSpark(rets, "#49b6ff")}</div>`
          }
          <div style="display:flex;justify-content:space-between;font-size:11px;color:#b8c7dc;">
            <span>Return: <b>${r.mean_return.toFixed(1)}</b></span>
            <span>Time: <b>${(r.elapsed_s / 60).toFixed(1)}m</b></span>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:auto;">
            ${r.checkpoint ? `<a class="btn-link" href="./?live=1&checkpoint=${encodeURIComponent(r.checkpoint)}" target="_blank">Play 3D ↗</a>` : ""}
            ${r.sim_url ? `<a class="btn-link" style="background:rgba(73,182,255,0.14);border-color:rgba(73,182,255,0.4);color:#8dd1ff;" href="${r.sim_url}" target="_blank">Replay HTML ↗</a>` : ""}
            ${r.report_url ? `<a class="btn-link" style="background:rgba(255,255,255,0.06);border-color:rgba(255,255,255,0.18);color:#d6e2f2;" href="${r.report_url}" target="_blank">Report ↗</a>` : ""}
          </div>
        </section>`;
      })
      .join("");

    this.root.innerHTML = `
      <div class="ts-shell">
        <header class="ts-topbar">
          <div class="ts-brand">
            <h1>Rocket Car RL · Runs &amp; Gemma Explorer</h1>
            <span class="ts-conn">${this.tuning.length} tuning runs · ${this.training.length} training runs</span>
          </div>
          <div class="ts-top-actions">
            <button id="btn-refresh">Refresh</button>
            <a class="btn-link" style="background:rgba(73,182,255,0.16);border-color:rgba(73,182,255,0.45);color:#9ad8ff;" href="./train.html">Training Studio ↗</a>
            <a class="btn-link" href="./?live=1">3D Playground ↗</a>
          </div>
        </header>

        <main style="padding:18px 22px 36px;max-width:1460px;width:100%;margin:0 auto;">
          <h2 style="font-size:12px;letter-spacing:0.09em;text-transform:uppercase;color:#9cb0c9;margin:0 0 10px;">
            Gemma Visual Reward-Weight Tuning Runs
          </h2>
          ${tuneHtml}

          <div style="display:flex;justify-content:space-between;align-items:center;margin:24px 0 10px;">
            <h2 style="font-size:12px;letter-spacing:0.09em;text-transform:uppercase;color:#9cb0c9;margin:0;">
              All Training Runs (${filtered.length})
            </h2>
            <select id="lvl-filter">
              <option value="all">All levels</option>
              ${levels.map((l) => `<option value="${l}" ${l === this.filterLevel ? "selected" : ""}>${l}</option>`).join("")}
            </select>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px;">
            ${trainCards}
          </div>
        </main>
      </div>
    `;

    this.root.querySelector("#btn-refresh")?.addEventListener("click", () => void this.load());
    this.root.querySelector("#lvl-filter")?.addEventListener("change", (e) => {
      this.filterLevel = (e.target as HTMLSelectElement).value;
      this.render();
    });
  }
}

new RunsExplorerApp();

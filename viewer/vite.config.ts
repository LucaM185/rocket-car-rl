import { createReadStream, existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { defineConfig, type Plugin } from "vite";

const MIME: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".bin": "application/octet-stream",
  ".js": "application/javascript",
  ".css": "text/css",
  ".svg": "image/svg+xml",
};

function safeReadJson(p: string): Record<string, unknown> | null {
  try {
    return JSON.parse(readFileSync(p, "utf-8")) as Record<string, unknown>;
  } catch {
    return null;
  }
}

function runsExplorerPlugin(): Plugin {
  const runsRoot = resolve(__dirname, "..", "runs");

  return {
    name: "rocket-car-runs-explorer",
    configureServer(server) {
      // 1. JSON index of ALL training runs AND Gemma reward-weight tuning runs
      server.middlewares.use("/api/runs", (_req, res) => {
        const training: unknown[] = [];
        const tuning: unknown[] = [];
        if (existsSync(runsRoot)) {
          for (const entry of readdirSync(runsRoot, { withFileTypes: true })) {
            if (!entry.isDirectory()) continue;
            const d = join(runsRoot, entry.name);
            const sumPath = join(d, "summary.json");
            const metPath = join(d, "metrics.json");
            if (existsSync(sumPath)) {
              const s = safeReadJson(sumPath);
              if (s) {
                tuning.push({
                  id: entry.name,
                  mtime: statSync(sumPath).mtimeMs,
                  report_url: existsSync(join(d, "morning_report.html")) ? `/runs/${entry.name}/morning_report.html` : null,
                  ...s,
                });
              }
            } else if (existsSync(metPath)) {
              const m = safeReadJson(metPath);
              if (m) {
                const hist = Array.isArray(m.history) ? (m.history as Record<string, unknown>[]) : [];
                const last = hist.length > 0 ? hist[hist.length - 1] : {};
                const ckptBest = existsSync(join(d, "best.pt")) ? `runs/${entry.name}/best.pt` : null;
                const ckptFinal = existsSync(join(d, "final.pt")) ? `runs/${entry.name}/final.pt` : null;
                const replays = Array.isArray(m.replay_files) ? (m.replay_files as string[]) : [];
                training.push({
                  id: entry.name,
                  mtime: statSync(metPath).mtimeMs,
                  level: m.level,
                  seed: m.seed,
                  device: m.device,
                  total_steps: m.total_steps,
                  elapsed_s: m.elapsed_s,
                  sps: m.sps,
                  best_eval_sr: m.best_eval_sr,
                  final_eval_sr: m.final_eval_sr,
                  mean_return: last.mean_return ?? 0,
                  reward_weights: m.reward_weights ?? {},
                  history: hist.map((h) => ({
                    update: h.update,
                    mean_return: h.mean_return,
                    eval_sr: h.eval_sr,
                    train_sr: h.train_sr,
                  })),
                  report_url: existsSync(join(d, "report.html")) ? `/runs/${entry.name}/report.html` : null,
                  sim_url: existsSync(join(d, "simulation.html")) ? `/runs/${entry.name}/simulation.html` : null,
                  outcome_map_url: existsSync(join(d, "outcome_map.png")) ? `/runs/${entry.name}/outcome_map.png` : null,
                  checkpoint: ckptBest || ckptFinal,
                  replays: replays.map((r) => `/runs/${entry.name}/${r}`),
                });
              }
            }
          }
        }
        training.sort((a: any, b: any) => b.mtime - a.mtime);
        tuning.sort((a: any, b: any) => b.mtime - a.mtime);
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        res.end(JSON.stringify({ training, tuning }));
      });

      // 1b. Live real-time status of ANY active CLI or UI training run (runs/.active_train.json)
      server.middlewares.use("/api/live_train", (_req, res) => {
        const ptr = join(runsRoot, ".active_train.json");
        res.setHeader("Content-Type", "application/json; charset=utf-8");
        if (existsSync(ptr)) {
          const data = safeReadJson(ptr);
          if (data) {
            res.end(JSON.stringify(data));
            return;
          }
        }
        res.end(JSON.stringify({ state: "idle" }));
      });

      // 2. Read-only static file serving of /runs/* (reports, outcome maps, simulation.html, replays)
      server.middlewares.use("/runs", (req, res, next) => {
        const cleanUrl = (req.url || "/").split("?")[0];
        const target = resolve(runsRoot, `.${decodeURIComponent(cleanUrl)}`);
        if (!target.startsWith(runsRoot) || !existsSync(target) || statSync(target).isDirectory()) {
          next();
          return;
        }
        res.setHeader("Content-Type", MIME[extname(target).toLowerCase()] || "application/octet-stream");
        createReadStream(target).pipe(res);
      });
    },
  };
}

export default defineConfig({
  base: "./",
  plugins: [runsExplorerPlugin()],
  server: {
    port: 5173,
    host: "127.0.0.1",
  },
  build: {
    outDir: "dist",
    assetsDir: "assets",
    target: "es2022",
    rollupOptions: {
      input: {
        playground: resolve(__dirname, "index.html"),
        train: resolve(__dirname, "train.html"),
        runs: resolve(__dirname, "runs.html"),
      },
    },
  },
});

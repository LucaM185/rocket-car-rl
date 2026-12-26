"""Milestone 5: Overnight reward tuning with Gemma 4 E2B vs Random Search baseline.

- LLM ONLY proposes bounded numerical reward weights as schema-validated JSON.
- Fixed `check_success()` objective code is NEVER shown as editable or modified.
- Ollama backend uses `keep_alive: 0` right after proposal batch to unload model RAM before training.
- Runs with 16 concurrent short-context requests when proposing 16 candidates.
- Survives crashes, invalid JSON, and NaNs; persists resumable state; respects wall-time budget.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any
import urllib.request
import numpy as np

from .levels import LEVEL_SPECS, WeightBound
from .ppo import PPOConfig, train_ppo
from .report import write_morning_report
from .tuner_viz import encode_png_base64, render_outcome_map_png


def validate_and_clamp_weights(raw: dict[str, Any], bounds: dict[str, WeightBound]) -> dict[str, float]:
    """Schema-validate numeric weights only and clamp strictly into fixed bounds."""
    out: dict[str, float] = {}
    for k, b in bounds.items():
        if k not in raw:
            raise ValueError(f"Missing key '{k}'")
        v = raw[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Key '{k}' is not numeric: {v!r}")
        fv = float(v)
        if not np.isfinite(fv):
            raise ValueError(f"Key '{k}' is non-finite: {fv}")
        out[k] = float(np.clip(fv, b.low, b.high))
    return out


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract the first JSON object from an LLM response."""
    text = text.strip()
    # Strip markdown fences if present
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("No JSON object found in response")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")
    return obj


def cluster_outcomes(features: list[dict[str, float]], max_clusters: int = 4) -> list[dict[str, Any]]:
    """Lightweight deterministic k-means clustering over trajectory outcome features."""
    if not features:
        return []
    keys = ["dist_goal", "dist_start", "max_height", "pitch_deg", "roll_deg", "up_y", "speed", "ceiling_s"]
    X = np.array([[float(f.get(k, 0.0)) for k in keys] for f in features], dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=100.0, neginf=-100.0)
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-4)
    Z = (X - mu) / sd

    k = min(max_clusters, len(features))
    if k <= 1:
        labels = np.zeros(len(features), dtype=np.int32)
    else:
        rng = np.random.default_rng(0)
        centers = Z[rng.choice(len(features), size=k, replace=False)].copy()
        labels = np.zeros(len(features), dtype=np.int32)
        for _ in range(12):
            dists = np.sum((Z[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = np.argmin(dists, axis=1)
            for c in range(k):
                m = labels == c
                if np.any(m):
                    centers[c] = Z[m].mean(axis=0)

    clusters: list[dict[str, Any]] = []
    for c in range(k):
        idx = np.nonzero(labels == c)[0]
        if idx.size == 0:
            continue
        sub = X[idx]
        c_mean = sub.mean(axis=0)
        # Representative closest to cluster mean
        rep_local = int(np.argmin(np.sum((Z[idx] - Z[idx].mean(axis=0)) ** 2, axis=1)))
        rep = features[int(idx[rep_local])]
        succ_pct = 100.0 * float(np.mean([features[int(i)].get("success", 0.0) for i in idx]))
        fell_pct = 100.0 * float(np.mean([features[int(i)].get("fell", 0.0) for i in idx]))
        pose_desc = "upright" if rep.get("up_y", 1.0) > 0.7 else ("on roof" if rep.get("up_y", 1.0) < -0.5 else "on side")
        summary = (
            f"{succ_pct:.0f}% success, {fell_pct:.0f}% fell; rep rotated "
            f"{rep.get('pitch_deg', 0.0):.0f}° pitch / {rep.get('roll_deg', 0.0):.0f}° roll, "
            f"max_h {rep.get('max_height', 0.0):.1f} m, landed {pose_desc}, "
            f"{rep.get('dist_start', 0.0):.1f} m from start, {rep.get('dist_goal', 0.0):.1f} m from goal"
        )
        clusters.append({"count": int(idx.size), "summary": summary, "mean_dist_goal": float(c_mean[0])})
    clusters.sort(key=lambda d: -d["count"])
    return clusters


class LLMBackend(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def propose_batch(
        self,
        prompts: list[str],
        concurrency: int = 16,
        image_b64: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> list[str]: ...

    def unload(self) -> None:
        """Optional hook to free model memory while PPO training runs."""
        return None


class OllamaBackend(LLMBackend):
    """Local Ollama backend (default: gemma4:e2b) with concurrency and memory unload."""

    def __init__(self, model: str = "gemma4:e2b", host: str = "http://127.0.0.1:11434", timeout_s: float = 120.0) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s

    @property
    def name(self) -> str:
        return f"ollama:{self.model}"

    def _one(self, prompt: str, image_b64: str | None = None, json_schema: dict[str, Any] | None = None) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": json_schema if json_schema is not None else "json",
            "think": False,
            "options": {"temperature": 0.9, "num_predict": 480, "num_ctx": 2048},
            "keep_alive": "2m",
        }
        if image_b64:
            body["images"] = [image_b64]
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data.get("response", ""))
        except Exception:
            if image_b64:
                # Fallback to text-only if a swapped backend/model doesn't support images
                return self._one(prompt, image_b64=None, json_schema=json_schema)
            raise

    def propose_batch(
        self,
        prompts: list[str],
        concurrency: int = 16,
        image_b64: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> list[str]:
        results = [""] * len(prompts)
        workers = max(1, min(concurrency, len(prompts)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(self._one, p, image_b64, json_schema): i for i, p in enumerate(prompts)}
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                try:
                    results[idx] = fut.result()
                except Exception as exc:
                    results[idx] = f"ERROR: {exc}"
        return results

    def unload(self) -> None:
        """Unload model from unified memory immediately before PPO training starts."""
        try:
            payload = json.dumps({"model": self.model, "prompt": "", "keep_alive": 0}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.host}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                resp.read()
        except Exception:
            pass


class LlamaCppBackend(LLMBackend):
    """Direct llama.cpp (`llama-server`) backend tuned for Apple Silicon unified memory:

    - Streams Gemma 4 E2B's massive 262k-vocab embedding tables (`per_layer_token_embd.weight`
      and `token_embd.weight`) from disk via OS `--mmap` on CPU (`-ot ...=CPU`, no `--mlock`),
      freeing Metal VRAM for a large quantized KV cache (`-c 65536`, `-ctk q8_0 -ctv q8_0`,
      `-fa on`, `-np 16`, `--cache-reuse 256`).
    - Starts `llama-server` on demand for the proposal batch and terminates it in `unload()`
      so 100% of RAM/GPU is freed before PPO training starts.
    """

    def __init__(
        self,
        gguf_path: str | None = None,
        hf_repo: str = "ggml-org/gemma-4-E2B-it-GGUF:Q4_0",
        mmproj_path: str | None = None,
        host: str = "127.0.0.1",
        port: int = 18081,
        ctx_size: int = 65536,
        kv_type: str = "q8_0",
        parallel_slots: int = 16,
        stream_embeddings_from_disk: bool = True,
        server_bin: str = "llama-server",
        timeout_s: float = 180.0,
    ) -> None:
        self.gguf_path = gguf_path
        self.hf_repo = hf_repo
        self.mmproj_path = mmproj_path
        self.host = host
        self.port = int(port)
        self.ctx_size = int(ctx_size)
        self.kv_type = str(kv_type)
        self.parallel_slots = int(parallel_slots)
        self.stream_embeddings_from_disk = bool(stream_embeddings_from_disk)
        self.server_bin = server_bin
        self.timeout_s = float(timeout_s)
        self._proc: subprocess.Popen[Any] | None = None
        self._log_path = Path(tempfile.gettempdir()) / f"llama_server_{self.port}.log"
        self.last_startup_log: str = ""

    @property
    def name(self) -> str:
        src = Path(self.gguf_path).name if self.gguf_path else self.hf_repo
        return f"llama.cpp:{src}(ctx={self.ctx_size},kv={self.kv_type},mmap_embd={self.stream_embeddings_from_disk})"

    def _build_cmd(self) -> list[str]:
        cmd = [
            self.server_bin,
            "--host", self.host,
            "--port", str(self.port),
            "-ngl", "99",
            "--mmap",
            "-fa", "on",
            "-ctk", self.kv_type,
            "-ctv", self.kv_type,
            "-c", str(self.ctx_size),
            "-np", str(self.parallel_slots),
            "--cache-reuse", "256",
            "--reasoning-budget", "0",
        ]
        # Auto-detect locally cached standalone Gemma 4 E2B GGUF + mmproj to avoid HF network startup latency
        cache_dir = Path.home() / "Library" / "Caches" / "llama.cpp"
        default_gguf = cache_dir / "gemma-4-E2B-it-Q4_0.gguf"
        default_mmproj = cache_dir / "mmproj-gemma-4-E2B-it-Q8_0.gguf"
        gguf = self.gguf_path or (str(default_gguf) if default_gguf.exists() else None)
        mmproj = self.mmproj_path or (str(default_mmproj) if default_mmproj.exists() else None)
        if gguf:
            cmd += ["-m", gguf]
        else:
            cmd += ["-hf", self.hf_repo]
        if mmproj:
            cmd += ["--mmproj", mmproj]
        if self.stream_embeddings_from_disk:
            # Keep 262k-vocab embedding tables mmap-streamed from disk on CPU instead of Metal VRAM
            cmd += ["-ot", r"per_layer_token_embd\.weight=CPU,token_embd\.weight=CPU"]
        return cmd

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        cmd = self._build_cmd()
        self._log_f = open(self._log_path, "w", encoding="utf-8")
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_f,
            stderr=subprocess.STDOUT,
        )
        t0 = time.perf_counter()
        health_url = f"http://{self.host}:{self.port}/health"
        while time.perf_counter() - t0 < self.timeout_s:
            if self._proc.poll() is not None:
                self._log_f.flush()
                out = self._log_path.read_text(encoding="utf-8", errors="replace")
                self.last_startup_log = out[-2000:]
                raise RuntimeError(f"llama-server exited early (code={self._proc.returncode}): {self.last_startup_log}")
            try:
                with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.25)
        self.unload()
        raise TimeoutError(f"llama-server did not become ready on {health_url} within {self.timeout_s:.0f}s")

    def _one(self, prompt: str, image_b64: str | None = None, json_schema: dict[str, Any] | None = None) -> str:
        if image_b64:
            content: Any = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ]
        else:
            content = prompt
        body: dict[str, Any] = {
            "model": "gemma4-e2b",
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.9,
            "max_tokens": 480,
            "cache_prompt": True,
        }
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reward_weights", "strict": True, "schema": json_schema},
            }
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"http://{self.host}:{self.port}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"])
        except Exception:
            if image_b64:
                return self._one(prompt, image_b64=None, json_schema=json_schema)
            raise

    def propose_batch(
        self,
        prompts: list[str],
        concurrency: int = 16,
        image_b64: str | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> list[str]:
        self._ensure_started()
        results = [""] * len(prompts)
        workers = max(1, min(concurrency, self.parallel_slots, len(prompts)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(self._one, p, image_b64, json_schema): i for i, p in enumerate(prompts)}
            for fut in as_completed(fut_map):
                idx = fut_map[fut]
                try:
                    results[idx] = fut.result()
                except Exception as exc:
                    results[idx] = f"ERROR: {exc}"
        return results

    def unload(self) -> None:
        """Terminate llama-server cleanly to free 100% of RAM & Metal GPU before PPO training."""
        if self._proc is None:
            return
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5.0)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=3.0)
            except Exception:
                pass
        finally:
            self._proc = None
            lf = getattr(self, "_log_f", None)
            if lf is not None:
                try:
                    lf.close()
                except Exception:
                    pass
                self._log_f = None


def build_weights_json_schema(bounds: dict[str, WeightBound]) -> dict[str, Any]:
    """Build an Ollama structured-output JSON schema guaranteeing every weight key is emitted."""
    props: dict[str, Any] = {k: {"type": "number"} for k in bounds.keys()}
    props["reason"] = {"type": "string"}
    return {
        "type": "object",
        "properties": props,
        "required": list(bounds.keys()) + ["reason"],
    }


def sample_random_weights(bounds: dict[str, WeightBound], rng: np.random.Generator) -> dict[str, float]:
    return {k: round(float(rng.uniform(b.low, b.high)), 5) for k, b in bounds.items()}


def build_prompt(
    objective_text: str,
    bounds: dict[str, WeightBound],
    best_attempts: list[dict[str, Any]],
    last_clusters: list[dict[str, Any]],
    variant_idx: int,
    has_image: bool = False,
    style_goal: str = "",
) -> str:
    bound_desc = ", ".join(f'"{k}": [{b.low}, {b.high}]' for k, b in bounds.items())
    hist_lines = []
    for a in best_attempts[:4]:
        hist_lines.append(
            f"  SR={a['eval_sr']*100:.1f}% ret={a.get('mean_return', 0.0):.1f} weights={json.dumps(a['weights'])}"
        )
    hist_txt = "\n".join(hist_lines) if hist_lines else "  (none yet)"
    clus_txt = "; ".join(f"{c['count']}x({c['summary']})" for c in last_clusters[:4]) or "none yet"
    vis_note = (
        "An outcome map image is attached (Top-Down + Side Elevation): "
        "green=success, amber=stuck/stopped, red=fell/inverted, white=waypoints. "
        "Study visually WHERE cars get stuck, fall, orbit, or stop!\n"
        if has_image
        else ""
    )
    style_note = f"Behaviour & path quality goal: {style_goal}\n" if style_goal else ""
    return (
        f"Tune numeric PPO reward weights ONLY (no code). Objective: {objective_text}\n"
        f"{style_note}"
        f"{vis_note}"
        f"Allowed bounds JSON: {{{bound_desc}}}\n"
        f"Best past attempts:\n{hist_txt}\n"
        f"Recent outcome clusters: {clus_txt}\n"
        f"Propose distinct candidate #{variant_idx} to improve BOTH true evaluation success rate AND clean, smooth, human-like paths (no spinning, no orbiting/hovering near target, minimal wasted thrust, clean obstacle clearance). "
        f'Reply with ONLY a single JSON object containing exact weight keys (float values) and optionally "reason" (<=18 words describing what you saw & changed).'
    )


@dataclass
class TuneConfig:
    level: str = "level3_flip"
    rounds: int = 2
    candidates_per_round: int = 16
    concurrency: int = 16
    short_steps: int = 65_536
    mid_steps: int = 131_072
    final_steps: int = 262_144
    num_cars: int = 512
    rollout_steps: int = 32
    time_budget_s: float = 3600.0
    seed: int = 42
    backend: str = "llama_cpp"  # "llama_cpp" (direct mmap embeddings + large KV cache) or "ollama"
    model: str = "gemma4:e2b"
    gguf_path: str | None = None
    hf_repo: str = "ggml-org/gemma-4-E2B-it-GGUF:Q4_0"
    mmproj_path: str | None = None
    ctx_size: int = 65536
    kv_type: str = "q8_0"
    stream_embeddings_from_disk: bool = True
    numba_threads: int = 8
    torch_threads: int = 2
    device: str = "auto"
    resume_from: str | None = None
    style_goal: str = (
        "Make the path and behaviour look smooth, decisive, and human-like: face forward along the motion "
        "direction, avoid spinning/donuts, avoid needlessly orbiting or hovering around the target, cut "
        "thrusters to land cleanly on wheels, evade walls instead of wedging, and use suction cleanly."
    )


def _run_successive_halving(
    cfg: TuneConfig,
    candidates: list[dict[str, float]],
    base_dir: Path,
    source: str,
    rnd: int,
    budget_tracker: dict[str, int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run 3-stage successive halving (16 -> 4 -> 1) and return all results + best entry."""
    stages = [
        (len(candidates), cfg.short_steps, "s1"),
        (max(1, len(candidates) // 4), cfg.mid_steps, "s2"),
        (1, cfg.final_steps, "s3"),
    ]
    active = list(enumerate(candidates))
    all_entries: list[dict[str, Any]] = []
    best_entry: dict[str, Any] = {"eval_sr": -1.0, "weights": candidates[0], "report_rel": "", "clusters": []}

    for stage_idx, (keep_k, steps, tag) in enumerate(stages):
        stage_results = []
        for orig_i, w in active:
            run_dir = base_dir / f"{source}_r{rnd}_{tag}_c{orig_i:02d}"
            ppo_cfg = PPOConfig(
                level=cfg.level,
                seed=cfg.seed + rnd * 100 + orig_i,
                num_cars=cfg.num_cars,
                rollout_steps=cfg.rollout_steps,
                total_steps=steps,
                eval_interval=9999,
                replay_interval=9999,
                numba_threads=cfg.numba_threads,
                torch_threads=cfg.torch_threads,
                device=cfg.device,
                curriculum=False,
            )
            try:
                summary = train_ppo(
                    ppo_cfg,
                    run_dir=run_dir,
                    reward_weights=w,
                    verbose=False,
                    record_replays=(stage_idx == len(stages) - 1),
                    resume_from=Path(cfg.resume_from) if cfg.resume_from else None,
                )
                sr = float(summary["best_eval_sr"])
                mean_ret = float(summary.get("history", [{}])[-1].get("mean_return", 0.0)) if summary.get("history") else 0.0
                feats = summary.get("eval_features", [])
                if not np.isfinite(sr):
                    sr = 0.0
            except Exception as exc:
                sr = 0.0
                mean_ret = 0.0
                feats = []
                (run_dir / "error.txt").parent.mkdir(parents=True, exist_ok=True)
                (run_dir / "error.txt").write_text(str(exc), encoding="utf-8")

            # Save diagnostic outcome map PNG for EVERY candidate (~2 ms, 8 KB) so Round 2+ ALWAYS has vision!
            img_rel = ""
            if feats:
                world_tmp, cfg_tmp = LEVEL_SPECS[cfg.level].build_world(0.0)
                wps_tmp = None
                if cfg.level == "level10_gauntlet":
                    from .levels import _get_gauntlet_course
                    wps_tmp = [wp.pos for wp in _get_gauntlet_course().waypoints]
                map_path = run_dir / "outcome_map.png"
                render_outcome_map_png(
                    map_path,
                    world_tmp,
                    feats,
                    title=f"{source.upper()} R{rnd} {tag} C{orig_i:02d} SR={sr*100:.1f}% RET={mean_ret:.1f}",
                    waypoints=wps_tmp,
                    goal=cfg_tmp.goal_pos,
                )
                img_rel = f"{run_dir.name}/outcome_map.png"

            replays = summary.get("replay_files", []) if "summary" in locals() and isinstance(summary, dict) else []
            replay_rel = f"{run_dir.name}/{replays[-1]}" if replays else ""
            budget_tracker["steps"] += steps
            entry = {
                "source": source,
                "round": rnd,
                "stage": tag,
                "candidate": orig_i,
                "eval_sr": sr,
                "mean_return": round(mean_ret, 2),
                "weights": w,
                "budget_steps": budget_tracker["steps"],
                "run_name": run_dir.name,
                "report_rel": f"{run_dir.name}/report.html",
                "sim_rel": f"{run_dir.name}/simulation.html",
                "image_rel": img_rel,
                "replay_rel": replay_rel,
                "ckpt_rel": f"{run_dir.name}/best.pt",
                "clusters": cluster_outcomes(feats),
                "features": feats[:128],
            }
            stage_results.append((entry, orig_i, w))
            all_entries.append(entry)
            if sr > best_entry["eval_sr"] or (abs(sr - best_entry["eval_sr"]) < 1e-6 and mean_ret > best_entry.get("mean_return", -1e9)):
                best_entry = entry

        stage_results.sort(key=lambda t: t[0]["eval_sr"], reverse=True)
        next_k = stages[stage_idx + 1][0] if stage_idx + 1 < len(stages) else 0
        active = [(orig_i, w) for _, orig_i, w in stage_results[:next_k]]

    return all_entries, best_entry


def run_tuning(cfg: TuneConfig, out_dir: Path, backend: LLMBackend | None = None) -> dict[str, Any]:
    """Run Gemma 4 E2B reward tuning AND a matched-budget Random Search baseline."""
    spec = LEVEL_SPECS[cfg.level]
    bounds = spec.weight_bounds
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"

    if backend is None:
        if cfg.backend == "llama_cpp":
            backend = LlamaCppBackend(
                gguf_path=cfg.gguf_path,
                hf_repo=cfg.hf_repo,
                mmproj_path=cfg.mmproj_path,
                ctx_size=cfg.ctx_size,
                kv_type=cfg.kv_type,
                parallel_slots=cfg.concurrency,
                stream_embeddings_from_disk=cfg.stream_embeddings_from_disk,
            )
        else:
            backend = OllamaBackend(model=cfg.model)

    rng = np.random.default_rng(cfg.seed)
    t_start = time.perf_counter()

    gemma_budget = {"steps": 0}
    rand_budget = {"steps": 0}
    gemma_best_attempts: list[dict[str, Any]] = []
    all_history: list[dict[str, Any]] = []
    round_logs: list[dict[str, Any]] = []
    last_clusters: list[dict[str, Any]] = []
    last_image_path: Path | None = None
    gemma_curve: list[dict[str, Any]] = []
    rand_curve: list[dict[str, Any]] = []
    gemma_best = {"eval_sr": -1.0, "mean_return": -1e9, "weights": spec.default_weights()}
    rand_best = {"eval_sr": -1.0, "mean_return": -1e9, "weights": spec.default_weights()}
    invalid_json_count = 0
    total_candidates = 0

    for rnd in range(1, cfg.rounds + 1):
        if time.perf_counter() - t_start >= cfg.time_budget_s:
            print(f"[Tune] Time budget reached before round {rnd}.")
            break

        img_b64 = encode_png_base64(last_image_path) if last_image_path and last_image_path.exists() else None
        # 1. Propose candidates concurrently from local multimodal LLM (sees outcome_map.png!), then UNLOAD
        prompts = [
            build_prompt(
                spec.objective_text, bounds, gemma_best_attempts, last_clusters, i,
                has_image=bool(img_b64), style_goal=cfg.style_goal,
            )
            for i in range(cfg.candidates_per_round)
        ]
        print(
            f"[Tune] Round {rnd}/{cfg.rounds}: requesting {len(prompts)} proposals from {backend.name} "
            f"(vision={'ON' if img_b64 else 'off'}, concurrency={cfg.concurrency})..."
        )
        t_llm = time.perf_counter()
        schema = build_weights_json_schema(bounds)
        raw_responses = backend.propose_batch(prompts, concurrency=cfg.concurrency, image_b64=img_b64, json_schema=schema)
        llm_s = time.perf_counter() - t_llm
        backend.unload()
        print(f"[Tune] LLM batch done in {llm_s:.1f}s (model unloaded).")

        gemma_cands: list[dict[str, float]] = []
        gemma_reasons: list[str] = []
        round_invalid = 0
        for raw_txt in raw_responses:
            try:
                obj = extract_json_object(raw_txt)
                reason = str(obj.get("reason", ""))[:180]
                gemma_cands.append(validate_and_clamp_weights(obj, bounds))
                gemma_reasons.append(reason)
            except Exception as exc:
                if round_invalid == 0:
                    print(f"[Tune] First JSON parse/validation error: {exc} | sample={raw_txt[:160]!r}")
                round_invalid += 1
                gemma_cands.append(sample_random_weights(bounds, rng))
                gemma_reasons.append("(random fallback — invalid JSON)")
        invalid_json_count += round_invalid
        total_candidates += len(gemma_cands)
        print(f"[Tune] Validated {len(gemma_cands) - round_invalid}/{len(gemma_cands)} LLM JSON proposals ({round_invalid} fallback).")

        prev_best_w = dict(gemma_best["weights"])
        # 2. Successive halving for Gemma candidates
        g_entries, g_rnd_best = _run_successive_halving(cfg, gemma_cands, out_dir, "gemma", rnd, gemma_budget)
        for e in g_entries:
            ci = e["candidate"]
            e["reason"] = gemma_reasons[ci] if ci < len(gemma_reasons) else ""
            e["weight_diff"] = {k: round(e["weights"][k] - prev_best_w.get(k, 0.0), 4) for k in e["weights"]}
            e.pop("features", None)
        gemma_best_attempts.extend(g_entries)
        all_history.extend(g_entries)
        gemma_best_attempts.sort(key=lambda e: (e["eval_sr"], e.get("mean_return", 0.0)), reverse=True)
        last_clusters = g_rnd_best.get("clusters", [])
        if g_rnd_best.get("image_rel"):
            last_image_path = out_dir / g_rnd_best["image_rel"]
        if g_rnd_best["eval_sr"] > gemma_best["eval_sr"] or (
            abs(g_rnd_best["eval_sr"] - gemma_best["eval_sr"]) < 1e-6
            and g_rnd_best.get("mean_return", -1e9) > gemma_best.get("mean_return", -1e9)
        ):
            gemma_best = {k: v for k, v in g_rnd_best.items() if k != "features"}
        gemma_curve.append({"round": rnd, "budget_steps": gemma_budget["steps"], "best_sr": round(gemma_best["eval_sr"], 4), "best_ret": round(gemma_best.get("mean_return", 0.0), 2)})

        # 3. Matched-budget Random Search baseline
        rand_cands = [sample_random_weights(bounds, rng) for _ in range(cfg.candidates_per_round)]
        r_entries, r_rnd_best = _run_successive_halving(cfg, rand_cands, out_dir, "random", rnd, rand_budget)
        for e in r_entries:
            e["reason"] = "random baseline"
            e["weight_diff"] = {k: round(e["weights"][k] - spec.default_weights().get(k, 0.0), 4) for k in e["weights"]}
            e.pop("features", None)
        all_history.extend(r_entries)
        if r_rnd_best["eval_sr"] > rand_best["eval_sr"] or (
            abs(r_rnd_best["eval_sr"] - rand_best["eval_sr"]) < 1e-6
            and r_rnd_best.get("mean_return", -1e9) > rand_best.get("mean_return", -1e9)
        ):
            rand_best = {k: v for k, v in r_rnd_best.items() if k != "features"}
        rand_curve.append({"round": rnd, "budget_steps": rand_budget["steps"], "best_sr": round(rand_best["eval_sr"], 4), "best_ret": round(rand_best.get("mean_return", 0.0), 2)})

        round_logs.append(
            {
                "round": rnd,
                "used_vision": bool(img_b64),
                "llm_s": round(llm_s, 1),
                "invalid_json": round_invalid,
                "gemma_best_sr": round(g_rnd_best["eval_sr"], 4),
                "gemma_best_ret": round(g_rnd_best.get("mean_return", 0.0), 2),
                "gemma_best_reason": g_rnd_best.get("reason", ""),
                "gemma_best_image": g_rnd_best.get("image_rel", ""),
                "gemma_best_replay": g_rnd_best.get("replay_rel", ""),
                "gemma_best_weights": g_rnd_best["weights"],
                "gemma_weight_diff": g_rnd_best.get("weight_diff", {}),
                "random_best_sr": round(r_rnd_best["eval_sr"], 4),
                "random_best_ret": round(r_rnd_best.get("mean_return", 0.0), 2),
                "random_best_image": r_rnd_best.get("image_rel", ""),
                "clusters": last_clusters,
            }
        )

        print(
            f"[Tune] Round {rnd} complete | Gemma best={gemma_best['eval_sr']*100:.1f}% (ret {gemma_best.get('mean_return',0):.1f}) "
            f"| Random best={rand_best['eval_sr']*100:.1f}% (ret {rand_best.get('mean_return',0):.1f})"
        )

        # Save resumable checkpoint state
        state = {
            "level": cfg.level,
            "round": rnd,
            "gemma_best": gemma_best,
            "rand_best": rand_best,
            "gemma_curve": gemma_curve,
            "rand_curve": rand_curve,
            "round_logs": round_logs,
            "all_entries": all_history,
            "invalid_json_count": invalid_json_count,
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    if gemma_best["eval_sr"] > rand_best["eval_sr"] + 1e-6:
        verdict = "Gemma beat Random Search"
    elif rand_best["eval_sr"] > gemma_best["eval_sr"] + 1e-6:
        verdict = "Gemma did NOT beat Random Search"
    else:
        verdict = "Tie with Random Search"

    report_data = {
        "level": cfg.level,
        "model_name": backend.name,
        "objective_text": spec.objective_text,
        "rounds": cfg.rounds,
        "total_candidates": total_candidates,
        "elapsed_s": round(elapsed, 2),
        "invalid_json_count": invalid_json_count,
        "gemma_best_sr": round(float(gemma_best["eval_sr"]), 4),
        "random_best_sr": round(float(rand_best["eval_sr"]), 4),
        "verdict": verdict,
        "default_weights": spec.default_weights(),
        "gemma_best_weights": gemma_best["weights"],
        "gemma_curve": gemma_curve,
        "random_curve": rand_curve,
        "last_clusters": last_clusters,
        "round_logs": round_logs,
        "all_entries": all_history,
        "top_attempts": [
            {
                "source": e["source"],
                "round": e["round"],
                "eval_sr": e["eval_sr"],
                "mean_return": e.get("mean_return", 0.0),
                "reason": e.get("reason", ""),
                "image_rel": e.get("image_rel", ""),
                "replay_rel": e.get("replay_rel", ""),
                "report_rel": e["report_rel"],
            }
            for e in sorted(all_history, key=lambda x: (x["eval_sr"], x.get("mean_return", 0.0)), reverse=True)[:10]
        ],
    }
    write_morning_report(out_dir / "morning_report.html", report_data)
    (out_dir / "summary.json").write_text(json.dumps(report_data, indent=2), encoding="utf-8")
    return report_data

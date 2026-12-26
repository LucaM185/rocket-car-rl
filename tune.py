"""CLI entry point for Milestone 5 overnight reward tuning (Gemma 4 E2B vs Random Search)."""

from __future__ import annotations

import argparse
from pathlib import Path
from rocket_car.levels import LEVEL_SPECS
from rocket_car.tuner import TuneConfig, run_tuning


def main() -> None:
    p = argparse.ArgumentParser(description="Tune reward weights with Gemma 4 E2B vs Random Search.")
    p.add_argument("--level", choices=list(LEVEL_SPECS), default="level3_flip")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--short-steps", type=int, default=65_536)
    p.add_argument("--mid-steps", type=int, default=131_072)
    p.add_argument("--final-steps", type=int, default=262_144)
    p.add_argument("--num-cars", type=int, default=512)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="mps")
    p.add_argument("--time-budget", type=float, default=3600.0)
    p.add_argument("--backend", choices=["llama_cpp", "ollama"], default="llama_cpp")
    p.add_argument("--model", type=str, default="gemma4:e2b")
    p.add_argument("--gguf", type=str, default=None, help="Optional local GGUF path for llama.cpp")
    p.add_argument("--hf-repo", type=str, default="ggml-org/gemma-4-E2B-it-GGUF:Q4_0", help="HuggingFace GGUF repo[:quant] for llama.cpp")
    p.add_argument("--mmproj", type=str, default=None, help="Optional local mmproj GGUF path for vision")
    p.add_argument("--ctx-size", type=int, default=65536, help="Total KV cache context size across slots (default 64K)")
    p.add_argument("--kv-type", type=str, default="q8_0", help="KV cache quantization type (q8_0, q4_0, f16)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--numba-threads", type=int, default=8)
    p.add_argument("--resume", type=str, default=None, help="Optional checkpoint .pt to fine-tune each candidate from")
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / f"tune_{args.level}"
    cfg = TuneConfig(
        level=args.level,
        rounds=args.rounds,
        candidates_per_round=args.candidates,
        concurrency=args.concurrency,
        short_steps=args.short_steps,
        mid_steps=args.mid_steps,
        final_steps=args.final_steps,
        num_cars=args.num_cars,
        device=args.device,
        time_budget_s=args.time_budget,
        backend=args.backend,
        model=args.model,
        gguf_path=args.gguf,
        hf_repo=args.hf_repo,
        mmproj_path=args.mmproj,
        ctx_size=args.ctx_size,
        kv_type=args.kv_type,
        seed=args.seed,
        numba_threads=args.numba_threads,
        resume_from=args.resume,
    )
    res = run_tuning(cfg, out_dir=out_dir)
    print(f"\n[Tune] {res['verdict']} | Gemma={res['gemma_best_sr']*100:.1f}% vs Random={res['random_best_sr']*100:.1f}%")
    print(f"[Tune] Morning report: {out_dir.resolve() / 'morning_report.html'}")


if __name__ == "__main__":
    main()

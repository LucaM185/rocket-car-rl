"""CLI entry point to evaluate a saved PPO checkpoint on fixed seeds and optionally record a replay."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
from rocket_car.ppo import evaluate_policy, load_checkpoint


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained rocket car checkpoint.")
    p.add_argument("checkpoint", type=str)
    p.add_argument("--level", type=str, default=None)
    p.add_argument("--num-cars", type=int, default=128)
    p.add_argument("--seed", type=int, default=9999)
    p.add_argument("--difficulty", type=float, default=None)
    p.add_argument("--record", type=str, default=None, help="Output replay stem (writes .json/.bin)")
    args = p.parse_args()

    model, obs_norm, cfg, ckpt = load_checkpoint(Path(args.checkpoint), torch.device("cpu"))
    level = args.level or cfg.level
    diff = args.difficulty if args.difficulty is not None else float(ckpt.get("metrics", {}).get("difficulty", cfg.difficulty))
    rec = Path(args.record) if args.record else None
    ev = evaluate_policy(level, model, obs_norm, torch.device("cpu"), num_cars=args.num_cars, seed=args.seed, difficulty=diff, record_path=rec)
    print(f"eval | level={level} diff={diff:.2f} seed={args.seed} n={args.num_cars} | success_rate={ev['success_rate']*100:.1f}% mean_return={ev['mean_return']:.2f}")
    if rec is not None:
        print(f"Replay saved to {rec.with_suffix('.json')}")


if __name__ == "__main__":
    main()

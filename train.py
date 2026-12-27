"""CLI entry point to train PPO on any rocket car level."""

from __future__ import annotations

import argparse
from pathlib import Path
from rocket_car.levels import LEVEL_SPECS
from rocket_car.ppo import PPOConfig, train_ppo


def main() -> None:
    p = argparse.ArgumentParser(description="Train Rocket Car PPO policy.")
    p.add_argument("--level", choices=list(LEVEL_SPECS), default="level1_drive")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-cars", type=int, default=512)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--total-steps", type=int, default=1_500_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.0015)
    p.add_argument("--device", choices=["auto", "cpu", "mps"], default="auto")
    p.add_argument("--numba-threads", type=int, default=4)
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--difficulty", type=float, default=0.0)
    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--no-replays", action="store_true")
    p.add_argument("--run-dir", type=str, default=None)
    p.add_argument("--eval-interval", type=int, default=8)
    p.add_argument("--replay-interval", type=int, default=16)
    p.add_argument("--resume", type=str, default=None, help="Optional checkpoint .pt to resume weights & obs_norm from")
    p.add_argument("--mixed", action="store_true", help="Train one unified generalist policy cycling across all training environments")
    p.add_argument("--mixed-levels", type=str, default=None, help="Comma-separated list of levels for --mixed")
    p.add_argument("--memory", action="store_true", help="Enable MinGRU recurrent memory head in ActorCritic")
    p.add_argument("--mem-dim", type=int, default=128, help="MinGRU hidden state dimension")
    p.add_argument("--hidden-dim", type=int, default=256, help="Actor & Critic MLP hidden width")
    p.add_argument("--vision-dim", type=int, default=None, help="Optional Fovea CNN output dim override")
    p.add_argument("--peri-dim", type=int, default=None, help="Optional Peripheral CNN output dim override")
    p.add_argument("--seq-len", type=int, default=16, help="MinGRU sequence chunk length for PPO updates")
    p.add_argument("--minibatch-size", type=int, default=4096, help="PPO minibatch size")
    args = p.parse_args()

    mixed_levels: tuple[str, ...] = ()
    if args.mixed or args.mixed_levels:
        if args.mixed_levels:
            mixed_levels = tuple(x.strip() for x in args.mixed_levels.split(",") if x.strip() in LEVEL_SPECS)
        else:
            mixed_levels = (
                "level1_drive",
                "level2_wall_jump",
                "level6_ceiling",
                "level7_parking",
                "level8_overtake",
                "level9_pole_chase",
                "level10_gauntlet",
                "level11_vision_holes",
                "level12_proc_arena",
            )

    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / (f"mixed_all_seed{args.seed}" if mixed_levels else f"{args.level}_seed{args.seed}")
    cfg = PPOConfig(
        level=args.level if not mixed_levels else mixed_levels[-1],
        seed=args.seed,
        num_cars=args.num_cars,
        rollout_steps=args.rollout_steps,
        total_steps=args.total_steps,
        lr=args.lr,
        ent_coef=args.ent_coef,
        device=args.device,
        numba_threads=args.numba_threads,
        torch_threads=args.torch_threads,
        difficulty=args.difficulty,
        curriculum=not args.no_curriculum,
        eval_interval=args.eval_interval,
        replay_interval=args.replay_interval,
        minibatch_size=args.minibatch_size,
        hidden_dim=args.hidden_dim,
        use_memory=args.memory,
        mem_dim=args.mem_dim,
        seq_len=args.seq_len,
        mixed_levels=mixed_levels,
    )
    if args.vision_dim is not None:
        cfg.vision_dim = args.vision_dim
        cfg.coord_conv = True
        cfg.vision_scale = 2.2
    if args.peri_dim is not None:
        cfg.peri_dim = args.peri_dim
    resume_path = Path(args.resume) if args.resume else None
    summary = train_ppo(cfg, run_dir=run_dir, verbose=True, record_replays=not args.no_replays, resume_from=resume_path)
    print(f"\nFinished: best_eval_sr={summary['best_eval_sr']*100:.1f}% | report={run_dir.resolve() / 'report.html'}")


if __name__ == "__main__":
    main()

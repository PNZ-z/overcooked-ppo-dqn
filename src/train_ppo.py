"""Train PPO against Greedy; run from the repository root with uv."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv


class ShapingSchedule(BaseCallback):
    """Linearly decay team shaping; leave delivery rewards unchanged."""

    def __init__(self, initial_weight, decay_steps):
        super().__init__()
        self.initial_weight = initial_weight
        self.decay_steps = decay_steps

    def _on_step(self):
        weight = self.initial_weight * max(
            0.0, 1.0 - self.num_timesteps / self.decay_steps
        )
        self.training_env.env_method("set_shaping_weight", weight)
        self.logger.record("train/shaping_weight", weight)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument("--horizon", type=int, default=400)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--shaping-weight", type=float, default=1.0)
    parser.add_argument("--shaping-decay-steps", type=int, default=None)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    parser.add_argument("--output", type=Path, default=Path("runs/ppo_seed0"))
    args = parser.parse_args()
    if args.total_timesteps <= 0 or args.n_steps <= 1 or args.batch_size <= 1:
        parser.error("timesteps must be positive; n-steps and batch-size must exceed 1")
    if args.n_steps % args.batch_size:
        parser.error("n-steps must be divisible by batch-size")
    if args.shaping_decay_steps is None:
        args.shaping_decay_steps = args.total_timesteps
    if args.shaping_decay_steps <= 0 or args.checkpoint_freq <= 0:
        parser.error("decay steps and checkpoint frequency must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")

    # A fresh directory prevents accidental replacement of an earlier experiment.
    args.output.mkdir(parents=True, exist_ok=False)
    env = SingleAgentOvercookedEnv(
        layout=args.layout, horizon=args.horizon, shaping_weight=args.shaping_weight
    )
    try:
        check_env(env, warn=True)
        monitored_env = Monitor(env, str(args.output / "train.monitor.csv"))
        config = vars(args).copy()
        config["output"] = str(args.output)
        config["algorithm"] = "ppo"
        config["teammate"] = "greedy"
        config["versions"] = {
            name: version(name)
            for name in ("stable-baselines3", "overcooked-ai", "numpy", "torch", "gymnasium")
        }
        (args.output / "config.json").write_text(
            json.dumps(config, indent=2), encoding="utf-8"
        )
        model = PPO(
            "MlpPolicy", monitored_env, seed=args.seed, device="cpu",
            n_steps=args.n_steps, batch_size=args.batch_size,
            learning_rate=args.learning_rate, policy_kwargs={"net_arch": [64, 64]},
            verbose=1,
        )
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=[
                ShapingSchedule(args.shaping_weight, args.shaping_decay_steps),
                CheckpointCallback(
                    save_freq=args.checkpoint_freq,
                    save_path=str(args.output / "checkpoints"), name_prefix="ppo",
                ),
            ],
        )
        model.save(args.output / "final_model")
        (args.output / "training_summary.json").write_text(
            json.dumps({"actual_timesteps": model.num_timesteps}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved model and configuration to {args.output}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

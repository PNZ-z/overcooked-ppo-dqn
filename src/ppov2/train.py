"""Train the approved PPO v2 entropy ablation: python -m src.ppov2.train."""

import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path
import subprocess

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv


ROOT = Path(__file__).resolve().parents[2]
EVENTS = ("onion_pickup", "potting_onion", "dish_pickup", "soup_pickup", "soup_delivery")


def linear_coefficient(step, start, end, horizon):
    if horizon <= 0:
        raise ValueError("Schedule horizon must be positive")
    fraction = min(max(step / horizon, 0.0), 1.0)
    return start + (end - start) * fraction


class MetricsEnv(SingleAgentOvercookedEnv):
    """Capture terminal events before Monitor and DummyVecEnv reset the episode."""

    def step(self, action_index):
        obs, reward, terminated, truncated, info = super().step(action_index)
        if terminated or truncated:
            stats = self.base_env.game_stats
            info["contributions"] = {
                f"{role}_{event}": len(stats[event][index])
                for index, role in enumerate(("learner", "teammate")) for event in EVENTS
            }
            for index, role in enumerate(("learner", "teammate")):
                info["contributions"][f"{role}_sparse_reward"] = float(
                    stats["cumulative_sparse_rewards_by_agent"][index])
                info["contributions"][f"{role}_shaped_reward"] = float(
                    stats["cumulative_shaped_rewards_by_agent"][index])
        return obs, reward, terminated, truncated, info


class TrainingDiagnostics(BaseCallback):
    def __init__(self, output, entropy_start=0.2, entropy_end=0.1,
                 entropy_horizon=300_000, shaping_horizon=100_000):
        super().__init__()
        self.output = Path(output)
        self.entropy_start = entropy_start
        self.entropy_end = entropy_end
        self.entropy_horizon = entropy_horizon
        self.shaping_horizon = shaping_horizon
        self.streams = {}
        self.writers = {}

    def close(self):
        for stream in self.streams.values():
            stream.close()

    def write_row(self, name, row):
        if name not in self.streams:
            stream = (self.output / f"{name}.csv").open("x", newline="", encoding="utf-8")
            self.streams[name] = stream
            self.writers[name] = csv.DictWriter(stream, fieldnames=list(row))
            self.writers[name].writeheader()
        self.writers[name].writerow(row)
        self.streams[name].flush()

    def update_schedules(self):
        self.model.ent_coef = linear_coefficient(
            self.num_timesteps, self.entropy_start, self.entropy_end, self.entropy_horizon)
        shaping = linear_coefficient(self.num_timesteps, 1.0, 0.0, self.shaping_horizon)
        self.training_env.env_method("set_shaping_weight", shaping)
        self.logger.record("train/entropy_coefficient", self.model.ent_coef)
        self.logger.record("train/shaping_weight", shaping)

    def _on_training_start(self):
        self.update_schedules()

    def _on_rollout_start(self):
        self.actions = np.zeros(6, dtype=int)
        self.sparse = np.zeros(2)
        self.shaped = np.zeros(2)
        self.negative_log_probs = []

    def _on_step(self):
        for action, info in zip(self.locals["actions"].reshape(-1), self.locals["infos"]):
            self.actions[int(action)] += 1
            self.sparse += info["sparse_r_by_agent"]
            self.shaped += info["shaped_r_by_agent"]
            if "contributions" in info:
                self.write_row("training_episodes", {
                    "timesteps": self.num_timesteps,
                    "mixed_return": info["episode"]["r"],
                    "episode_length": info["episode"]["l"],
                    **info["contributions"],
                })
        self.negative_log_probs.extend(
            (-self.locals["log_probs"].detach().cpu().numpy()).reshape(-1).tolist())
        self.update_schedules()
        return True

    def _on_rollout_end(self):
        self.write_row("training_rollouts", {
            "timesteps": self.num_timesteps,
            "entropy_coefficient_for_update": self.model.ent_coef,
            "shaping_weight_for_next_step": linear_coefficient(
                self.num_timesteps, 1.0, 0.0, self.shaping_horizon),
            # Sampled -log pi(a|s) estimates entropy; this is not exact entropy.
            "sampled_entropy_estimate": float(np.mean(self.negative_log_probs)),
            **{f"action_{i}_count": int(count) for i, count in enumerate(self.actions)},
            "learner_sparse_reward": self.sparse[0],
            "teammate_sparse_reward": self.sparse[1],
            "learner_shaped_reward": self.shaped[0],
            "teammate_shaped_reward": self.shaped[1],
        })

    def _on_training_end(self):
        self.close()


def train(output, total_timesteps=100_000, n_steps=1024, batch_size=64,
          checkpoint_freq=25_000, *, layout="cramped_room", model_version="v2"):
    output = Path(output)
    if total_timesteps <= 0 or n_steps <= 1 or batch_size <= 1 or n_steps % batch_size:
        raise ValueError("Use positive timesteps and n_steps divisible by batch_size (>1)")
    if checkpoint_freq <= 0:
        raise ValueError("checkpoint_freq must be positive")
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "algorithm": "ppo", "model_version": model_version, "seed": 0,
        "layout": layout, "teammate": "greedy", "horizon": 400,
        "total_timesteps": total_timesteps, "n_steps": n_steps, "batch_size": batch_size,
        "n_epochs": 10, "learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95,
        "clip_range": 0.2, "vf_coef": 0.5, "max_grad_norm": 0.5,
        "net_arch": [64, 64], "activation": "Tanh", "device": "cpu",
        "shaping_mode": "team", "shaping_weight": 1.0, "shaping_decay_steps": 100_000,
        "entropy_start": 0.2, "entropy_end": 0.1, "entropy_horizon": 300_000,
        "checkpoint_freq": checkpoint_freq, "output": str(output.resolve()),
        "versions": {name: version(name) for name in
                     ("stable-baselines3", "overcooked-ai", "numpy", "torch", "gymnasium")},
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=ROOT, text=True).strip(),
        "upstream_entropy_reference": "https://github.com/HumanCompatibleAI/overcooked_ai/"
            "blob/739950a079cdaed5a44fcc662efc40244c205d06/"
            "src/human_aware_rl/ppo/ppo_rllib_client.py",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    env = MetricsEnv(layout=layout)
    diagnostics = TrainingDiagnostics(output)
    try:
        check_env(env, warn=True)
        monitor = Monitor(env, str(output / "train.monitor.csv"))
        model = PPO(
            "MlpPolicy", monitor, seed=0, device="cpu", n_steps=n_steps,
            batch_size=batch_size, n_epochs=10, learning_rate=3e-4,
            gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.2,
            vf_coef=0.5, max_grad_norm=0.5, policy_kwargs={"net_arch": [64, 64]}, verbose=1,
        )
        model.learn(total_timesteps=total_timesteps, callback=[
            diagnostics,
            CheckpointCallback(save_freq=checkpoint_freq,
                               save_path=str(output / "checkpoints"), name_prefix="ppo"),
        ])
        model.save(output / "final_model")
        summary = {"actual_timesteps": model.num_timesteps,
                   "optimizer_updates": model._n_updates,
                   "final_entropy_coefficient": model.ent_coef,
                   "parameter_count": sum(p.numel() for p in model.policy.parameters())}
        (output / "training_summary.json").write_text(json.dumps(summary, indent=2),
                                                       encoding="utf-8")
        print(f"Saved PPO {model_version} to {output}", flush=True)
    finally:
        diagnostics.close()
        env.close()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/ppo_v2_seed0")
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--n-steps", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--checkpoint-freq", type=int, default=25_000)
    args = parser.parse_args()
    train(args.output, args.total_timesteps, args.n_steps, args.batch_size, args.checkpoint_freq)


if __name__ == "__main__":
    main()

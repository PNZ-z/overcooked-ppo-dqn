"""Train each PPO v3 phase with schedules measured in physical kitchen steps."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.ppov2.train import EVENTS, ROOT, linear_coefficient
from src.ppov3.self_play import SelfPlayEnv


RUN = ROOT / "runs/ppo_v3_seed0"
FROZEN = ROOT / "frozen/v3-11-28"
ENV_CONFIG = {"layout": "cramped_room", "horizon": 400}
ROLLOUT_STEPS = 1024
ENTROPY_HORIZON = 300_000
SHAPING_HORIZON = 200_000


class FineTuneEnv(SingleAgentOvercookedEnv):
    def step(self, action_index):
        obs, reward, terminated, truncated, info = super().step(action_index)
        if terminated or truncated:
            info["final_game_stats"] = info["episode"]["ep_game_stats"]
        return obs, reward, terminated, truncated, info


class PhaseMetrics(BaseCallback):
    def __init__(self, output, offset):
        super().__init__()
        self.output = output
        self.offset = offset
        self.episodes = []
        self.rollouts = []

    @property
    def phase_steps(self):
        return self.num_timesteps // self.training_env.num_envs

    def update_schedule(self):
        step = self.offset + self.phase_steps
        self.model.ent_coef = linear_coefficient(step, 0.2, 0.1, ENTROPY_HORIZON)
        self.shaping_weight = linear_coefficient(step, 1.0, 0.0, SHAPING_HORIZON)
        self.training_env.env_method("set_shaping_weight", self.shaping_weight)
        self.logger.record("train/entropy_coefficient", self.model.ent_coef)
        self.logger.record("train/shaping_weight", self.shaping_weight)

    def _on_training_start(self):
        self.update_schedule()

    def _on_rollout_start(self):
        self.actions = np.zeros((self.training_env.num_envs, 6), dtype=int)
        self.sparse = np.zeros(2)

    def _on_step(self):
        info = self.locals["infos"][0]
        for slot, action in enumerate(self.locals["actions"].reshape(-1)):
            self.actions[slot, int(action)] += 1
        self.sparse += info["sparse_r_by_agent"]
        stats = info.get("final_game_stats")
        if stats is not None:
            self.episodes.append({
                "environment_steps": self.offset + self.phase_steps,
                "team_sparse_reward": float(sum(stats["cumulative_sparse_rewards_by_agent"])),
                **{f"player_{i}_{event}": len(stats[event][i])
                   for i in range(2) for event in EVENTS},
            })
        self.update_schedule()
        return True

    def _on_rollout_end(self):
        self.rollouts.append({
            "environment_steps": self.offset + self.phase_steps,
            "phase_agent_transitions": self.num_timesteps,
            "entropy_coefficient_for_update": self.model.ent_coef,
            "shaping_weight_for_next_step": self.shaping_weight,
            "action_counts_by_learner_slot": self.actions.tolist(),
            "sparse_reward_by_player": self.sparse.tolist(),
        })

    def _on_training_end(self):
        for name, rows in (("training_episodes", self.episodes), ("training_rollouts", self.rollouts)):
            with (self.output / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")


def train_phase(run, phase, steps, seed=0):
    if phase not in ("selfplay", "greedy") or steps <= 0:
        raise ValueError("Select a valid phase and a positive environment-step budget")
    run = Path(run)
    self_play = phase == "selfplay"
    offset = 0
    parent = None
    parent_hash = None
    if not self_play:
        source = run / "selfplay"
        if not (source / "comparison.json").is_file():
            raise FileNotFoundError("Evaluate the frozen self-play policy before Greedy fine-tuning")
        parent = source / "final_model.zip"
        summary = json.loads((source / "training_summary.json").read_text(encoding="utf-8"))
        offset = summary["total_environment_steps"]
        parent_hash = hashlib.sha256(parent.read_bytes()).hexdigest()

    output = run / phase
    output.mkdir(parents=True, exist_ok=False)
    config = {
        **ENV_CONFIG, "algorithm": "ppo", "model_version": "v3", "phase": phase,
        "teammate": phase, "seed": seed, "device": "cpu", "requested_environment_steps": steps,
        "environment_step_offset": offset, "agent_samples_per_environment_step": 2 if self_play else 1,
        "rollout_steps_per_player": ROLLOUT_STEPS, "batch_size": 64, "n_epochs": 10,
        "learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95, "clip_range": 0.2,
        "net_arch": [64, 64], "activation": "Tanh", "reward": "team_sparse_plus_team_event_shaping",
        "shaping_schedule": [1.0, 0.0, SHAPING_HORIZON],
        "entropy_schedule": [0.2, 0.1, ENTROPY_HORIZON],
        "initialize_from": "../selfplay/final_model.zip" if parent else None,
        "initialize_from_sha256": parent_hash,
        "versions": {name: version(name) for name in ("stable-baselines3", "overcooked-ai", "numpy", "torch")},
    }
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    env = (SelfPlayEnv(**ENV_CONFIG) if self_play else
           Monitor(FineTuneEnv(teammate="greedy", **ENV_CONFIG)))
    try:
        if self_play:
            model = PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=ROLLOUT_STEPS,
                        batch_size=64, n_epochs=10, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                        clip_range=0.2, ent_coef=0.2, policy_kwargs={"net_arch": [64, 64]}, verbose=1)
        else:
            model = PPO.load(parent, env=env, device="cpu", seed=seed)
        slot_count = model.n_envs
        initial_epochs = model._n_updates
        model.learn(total_timesteps=steps * slot_count, reset_num_timesteps=True, callback=[
            PhaseMetrics(output, offset),
            CheckpointCallback(save_freq=25_000, save_path=str(output / "checkpoints"), name_prefix="ppo"),
        ])
        model.save(output / "final_model")
        if parent and hashlib.sha256(parent.read_bytes()).hexdigest() != parent_hash:
            raise RuntimeError("The self-play checkpoint changed during fine-tuning")
        environment_steps = model.num_timesteps // slot_count
        summary = {"phase_environment_steps": environment_steps,
                   "total_environment_steps": offset + environment_steps,
                   "phase_agent_transitions": model.num_timesteps,
                   "phase_optimizer_epochs": model._n_updates - initial_epochs,
                   "final_entropy_coefficient": model.ent_coef}
        (output / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary), flush=True)
    finally:
        env.close()

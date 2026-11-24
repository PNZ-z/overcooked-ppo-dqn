"""Isolated v1 ablation: learner-only shaping, unchanged team sparse reward.

Run from the repository root:
uv run python -B -m experiments.learner_shaping_ablation
Existing files are hashed before the experiment and checked again afterward.
"""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from overcooked_ai_py.mdp.actions import Action
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.train_ppo import ShapingSchedule


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "frozen/v1-11-23"
OUTPUT = ROOT / "runs/ppo_learner_shaping_seed0"
EVENTS = ("onion_pickup", "potting_onion", "dish_pickup", "soup_pickup", "soup_delivery")


class LearnerShapingEnv(SingleAgentOvercookedEnv):
    """Reuse the original transitions and change only the scalar reward."""

    def step(self, action_index):
        obs, _, terminated, truncated, info = super().step(action_index)
        learner_shaped = float(info["shaped_r_by_agent"][self.learner_idx])
        reward = info["sparse_reward"] + self.shaping_weight * learner_shaped
        return obs, float(reward), terminated, truncated, info


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_existing_files():
    snapshot = {}
    for directory, dirs, files in os.walk(ROOT):
        dirs[:] = [name for name in dirs if name not in {".git", ".venv", "__pycache__"}]
        for name in files:
            path = Path(directory) / name
            snapshot[str(path.relative_to(ROOT))] = sha256(path)
    return snapshot


def validate_ablation():
    """Check identical transitions and the exact intended reward difference."""
    old = SingleAgentOvercookedEnv(shaping_weight=0.5, horizon=80)
    new = LearnerShapingEnv(shaping_weight=0.5, horizon=80)
    different_rewards = 0
    try:
        old_obs, _ = old.reset(seed=123)
        new_obs, _ = new.reset(seed=123)
        np.testing.assert_array_equal(old_obs, new_obs)
        for action in np.random.default_rng(123).integers(0, 6, size=80):
            old_obs, old_reward, old_done, old_trunc, old_info = old.step(int(action))
            new_obs, new_reward, new_done, new_trunc, new_info = new.step(int(action))
            np.testing.assert_array_equal(old_obs, new_obs)
            assert (old_done, old_trunc) == (new_done, new_trunc)
            np.testing.assert_array_equal(old_info["shaped_r_by_agent"],
                                          new_info["shaped_r_by_agent"])
            assert np.isclose(new_reward, new_info["sparse_reward"]
                              + 0.5 * new_info["shaped_r_by_agent"][0])
            assert np.isclose(old_reward - new_reward,
                              0.5 * old_info["shaped_r_by_agent"][1])
            different_rewards += int(not np.isclose(old_reward, new_reward))
        assert different_rewards > 0, "Validation must exercise a teammate shaping event"
        check_env(new, warn=True)
    finally:
        old.close()
        new.close()
    return {"matched_transitions": 80, "reward_difference_steps": different_rewards,
            "sb3_check_env": "passed"}


def evaluate(model_path, label, config):
    model = PPO.load(model_path, device="cpu")
    rows = []
    for teammate in ("greedy", "stay", "random"):
        env = SingleAgentOvercookedEnv(layout=config["layout"], horizon=config["horizon"],
                                      teammate=teammate, shaping_weight=0.0)
        try:
            for seed in range(10_000, 10_020):
                obs, _ = env.reset(seed=seed)
                sparse = np.zeros(2)
                shaped = np.zeros(2)
                interactions = 0
                for step in range(config["horizon"]):
                    action = int(model.predict(obs, deterministic=True)[0])
                    interactions += int(action == Action.ACTION_TO_INDEX[Action.INTERACT])
                    obs, _, terminated, truncated, info = env.step(action)
                    sparse += info["sparse_r_by_agent"]
                    shaped += info["shaped_r_by_agent"]
                    if terminated or truncated:
                        break
                row = {"model": label, "teammate": teammate, "episode_seed": seed,
                       "steps": step + 1, "sparse_reward": float(sparse.sum()),
                       "learner_sparse_reward": float(sparse[0]),
                       "learner_shaped_reward": float(shaped[0]),
                       "teammate_shaped_reward": float(shaped[1]),
                       "learner_interact_actions": interactions}
                for event in EVENTS:
                    row[f"learner_{event}"] = len(env.base_env.game_stats[event][0])
                    row[f"teammate_{event}"] = len(env.base_env.game_stats[event][1])
                rows.append(row)
        finally:
            env.close()
        group = [row for row in rows if row["teammate"] == teammate]
        print(f'{label} + {teammate}: mean sparse={np.mean([r["sparse_reward"] for r in group]):.2f}',
              flush=True)
    with (OUTPUT / f"{label}_evaluation.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    before = snapshot_existing_files()
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "existing_files_before.json").write_text(json.dumps(before, indent=2),
                                                       encoding="utf-8")
    try:
        validation = validate_ablation()
        (OUTPUT / "validation.json").write_text(json.dumps(validation, indent=2),
                                                encoding="utf-8")
        config = json.loads((BASELINE / "config.json").read_text(encoding="utf-8"))
        config.update(output=str(OUTPUT), shaping_mode="learner_only",
                      baseline_sha256=sha256(BASELINE / "final_model.zip"))
        (OUTPUT / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        env = LearnerShapingEnv(layout=config["layout"], horizon=config["horizon"],
                               shaping_weight=config["shaping_weight"])
        try:
            # Match v1's environment check, seed, constructor, and SB3 defaults.
            check_env(env, warn=True)
            monitor = Monitor(env, str(OUTPUT / "train.monitor.csv"))
            model = PPO("MlpPolicy", monitor, seed=config["seed"], device="cpu",
                        n_steps=config["n_steps"], batch_size=config["batch_size"],
                        learning_rate=config["learning_rate"],
                        policy_kwargs={"net_arch": [64, 64]}, verbose=1)
            model.learn(total_timesteps=config["total_timesteps"], callback=[
                ShapingSchedule(config["shaping_weight"], config["shaping_decay_steps"]),
                CheckpointCallback(save_freq=config["checkpoint_freq"],
                                   save_path=str(OUTPUT / "checkpoints"), name_prefix="ppo"),
            ])
            model.save(OUTPUT / "final_model")
            (OUTPUT / "training_summary.json").write_text(
                json.dumps({"actual_timesteps": model.num_timesteps}, indent=2),
                encoding="utf-8")
        finally:
            env.close()
        rows = evaluate(BASELINE / "final_model.zip", "v1_team_shaping", config)
        rows += evaluate(OUTPUT / "final_model.zip", "learner_shaping", config)
        summaries = []
        numeric_keys = [key for key in rows[0] if key not in {"model", "teammate", "episode_seed"}]
        for label in ("v1_team_shaping", "learner_shaping"):
            for teammate in ("greedy", "stay", "random"):
                group = [r for r in rows if r["model"] == label and r["teammate"] == teammate]
                summaries.append({"model": label, "teammate": teammate, "episodes": len(group),
                                  **{f"mean_{key}": float(np.mean([r[key] for r in group]))
                                     for key in numeric_keys},
                                  "std_sparse_reward": float(np.std([r["sparse_reward"] for r in group]))})
        (OUTPUT / "comparison.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    finally:
        changed = [name for name, digest in before.items()
                   if not (ROOT / name).is_file() or sha256(ROOT / name) != digest]
        (OUTPUT / "existing_files_verification.json").write_text(
            json.dumps({"checked_files": len(before), "changed_files": changed}, indent=2),
            encoding="utf-8")
        if changed:
            raise RuntimeError(f"Existing files changed: {changed}")
    print(f"Completed. Existing {len(before)} files unchanged. Results: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

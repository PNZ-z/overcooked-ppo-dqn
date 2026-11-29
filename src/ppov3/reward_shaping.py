"""Fine-tune PPO v3.5-rs and its matched Greedy-only control."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from overcooked_ai_py.mdp.actions import Action, Direction
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from src.ppov2.archive import archive
from src.ppov2.evaluate import episode_row, summarize
from src.ppov2.train import ROOT
from src.ppov3.stay_curriculum import DESTINATION as PARENT_DIRECTORY
from src.ppov3.stay_curriculum import ONE_SOUP, evaluate as evaluate_stay, held_out_cases, write_json
from src.ppov3.train import ENTROPY_HORIZON, ENV_CONFIG, SHAPING_HORIZON, FineTuneEnv, PhaseMetrics


RUN = ROOT / "runs/ppo_v3_5_rs_seed0"
FROZEN = ROOT / "frozen/v3.5-rs-11-28"
PENALTY_BY_CONDITION = {"rs": 0.05, "control": 0.0}
BLOCK_THRESHOLD = 3
SEED = 0
VALIDATION_SEEDS = range(10_000, 10_020)


class ServingYieldEnv(FineTuneEnv):
    """Charge PPO for occupying a required serving tile while its partner holds soup."""

    def __init__(self, *, penalty, **kwargs):
        super().__init__(**kwargs)
        mdp = self.base_env.mdp
        floor = set(mdp.get_valid_player_positions())
        approaches = set()
        for serving in mdp.get_serving_locations():
            approaches.update(Action.move_in_direction(serving, d) for d in Direction.ALL_DIRECTIONS)
        approaches.intersection_update(floor)
        if len(approaches) != 1:
            raise ValueError("Serving yield shaping requires a single serving approach tile")
        self.serving_tile, = approaches
        self.penalty = penalty

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.block_streak = 0
        self.blocked_steps = 0
        self.teammate_ready_soup_steps = 0
        self.penalty_total = 0.0
        return obs, info

    @staticmethod
    def holds_ready_soup(player):
        held = player.held_object
        return held is not None and held.name == "soup" and held.is_ready

    def step(self, action_index):
        obs, reward, terminated, truncated, info = super().step(action_index)
        learner, teammate = self.base_env.state.players
        teammate_ready = self.holds_ready_soup(teammate)
        blocked = teammate_ready and learner.position == self.serving_tile and not self.holds_ready_soup(learner)
        self.block_streak = self.block_streak + 1 if blocked else 0
        self.blocked_steps += int(blocked)
        self.teammate_ready_soup_steps += int(teammate_ready)
        cost = self.penalty if self.block_streak >= BLOCK_THRESHOLD else 0.0
        self.penalty_total += cost
        info["serving_blocked"] = blocked
        info["serving_block_penalty"] = cost
        if terminated or truncated:
            info["serving_blocked_steps"] = self.blocked_steps
            info["teammate_ready_soup_steps"] = self.teammate_ready_soup_steps
            info["serving_block_penalty_total"] = self.penalty_total
        return obs, reward - cost, terminated, truncated, info


class ServingMetrics(PhaseMetrics):
    def _on_step(self):
        keep_training = super()._on_step()
        info = self.locals["infos"][0]
        if "serving_blocked_steps" in info:
            for key in ("serving_blocked_steps", "teammate_ready_soup_steps", "serving_block_penalty_total"):
                self.episodes[-1][key] = info[key]
        return keep_training

    def _on_rollout_end(self):
        super()._on_rollout_end()
        if len(self.rollouts) % 16 == 0 and self.episodes:
            recent = self.episodes[-20:]
            print(json.dumps({"phase_steps": self.phase_steps,
                              "recent_episodes": len(recent),
                              "mean_sparse_reward": sum(r["team_sparse_reward"] for r in recent) / len(recent),
                              "mean_serving_blocked_steps": sum(r["serving_blocked_steps"] for r in recent) / len(recent)}), flush=True)


def evaluate_pairings(model, label, *, teammates=("greedy", "stay", "random"), seeds=VALIDATION_SEEDS):
    rows = []
    interact = Action.ACTION_TO_INDEX[Action.INTERACT]
    for teammate in teammates:
        env = ServingYieldEnv(**ENV_CONFIG, teammate=teammate, shaping_weight=0.0, penalty=0.0)
        try:
            for seed in seeds:
                obs, _ = env.reset(seed=seed)
                interactions = 0
                done = truncated = False
                while not (done or truncated):
                    action = int(model.predict(obs, deterministic=True)[0])
                    interactions += int(action == interact)
                    obs, _, done, truncated, info = env.step(action)
                row = episode_row(env.base_env, label, teammate, seed, interactions)
                row["serving_blocked_steps"] = info["serving_blocked_steps"]
                row["teammate_ready_soup_steps"] = info["teammate_ready_soup_steps"]
                rows.append(row)
        finally:
            env.close()
    return rows


def evaluate(model, output, label):
    rows = evaluate_pairings(model, label)
    groups = summarize(rows)
    for group in groups:
        games = [row for row in rows if row["teammate"] == group["teammate"]]
        group["scoring_episodes"] = sum(row["sparse_reward"] > 0 for row in games)
        group["learner_scoring_episodes"] = sum(row["learner_sparse_reward"] > 0 for row in games)
        eligible = group["mean_teammate_ready_soup_steps"]
        group["serving_block_fraction_while_teammate_has_soup"] = (
            group["mean_serving_blocked_steps"] / eligible if eligible else None
        )
    probe = FineTuneEnv(**ENV_CONFIG, teammate="stay", shaping_weight=0.0)
    try:
        held_out = evaluate_stay(model, probe, "empty", held_out_cases(probe.base_env.mdp), label)
    finally:
        probe.close()
    with (output / "evaluation.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["start", *rows[0]])
        writer.writeheader()
        writer.writerows({"start": "standard", **row} for row in rows)
        writer.writerows({"start": "held_out_stay", **row, "serving_blocked_steps": 0,
                          "teammate_ready_soup_steps": 0} for row in held_out)
    write_json(output / "comparison.json", groups)
    stay = next(group for group in groups if group["teammate"] == "stay")
    successes = sum(row["learner_sparse_reward"] >= ONE_SOUP for row in held_out)
    assessment = {
        "standard_stay_mean": stay["mean_learner_sparse_reward"],
        "held_out_stay_successes": successes,
        "held_out_stay_episodes": len(held_out),
        "held_out_stay_mean": sum(row["learner_sparse_reward"] for row in held_out) / len(held_out),
        "solo_cooking_retained": stay["mean_learner_sparse_reward"] >= 2 * ONE_SOUP and successes >= 18,
    }
    write_json(output / "assessment.json", assessment)
    for group in groups:
        print(json.dumps({k: group[k] for k in ("teammate", "mean_sparse_reward",
                                               "mean_learner_sparse_reward", "mean_serving_blocked_steps",
                                               "mean_teammate_ready_soup_steps", "learner_scoring_episodes")}), flush=True)
    print(json.dumps(assessment), flush=True)


def train(condition, run, archive_root, steps):
    if steps <= 0:
        raise ValueError("Choose a positive step budget")
    output = run / condition
    destination = archive_root / condition
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(1)
    parent = PARENT_DIRECTORY / "final_model.zip"
    parent_hash = hashlib.sha256(parent.read_bytes()).hexdigest()
    manifest = json.loads((PARENT_DIRECTORY / "manifest.json").read_text(encoding="utf-8"))
    expected = next(entry["sha256"] for entry in manifest["files"] if entry["file"] == parent.name)
    if parent_hash != expected:
        raise RuntimeError("The Stay curriculum checkpoint does not match its frozen manifest")
    parent_summary = json.loads((PARENT_DIRECTORY / "training_summary.json").read_text(encoding="utf-8"))
    offset = parent_summary["total_environment_steps"]
    output.mkdir(parents=True, exist_ok=False)
    penalty = PENALTY_BY_CONDITION[condition]
    env = Monitor(ServingYieldEnv(**ENV_CONFIG, teammate="greedy", penalty=penalty))
    try:
        model = PPO.load(parent, env=env, device="cpu", seed=SEED, verbose=0)
        label = "ppo_v3_5_rs" if condition == "rs" else "ppo_v3_5_rs_control"
        write_json(output / "config.json", {
            **ENV_CONFIG, "algorithm": "ppo", "model_version": label, "teammate": "greedy",
            "condition": condition, "seed": SEED, "requested_environment_steps": steps,
            "environment_step_offset": offset, "rollout_steps": model.n_steps,
            "serving_block_threshold": BLOCK_THRESHOLD, "serving_block_penalty_per_step": penalty,
            "initialize_from": str(parent.relative_to(ROOT)), "initialize_from_sha256": parent_hash,
            "entropy_schedule": [0.2, 0.1, ENTROPY_HORIZON], "shaping_schedule": [1.0, 0.0, SHAPING_HORIZON],
            "evaluation_seeds": list(VALIDATION_SEEDS), "evaluation_uses_training_rewards": False,
        })
        model.learn(steps, callback=[ServingMetrics(output, offset),
                                    CheckpointCallback(25_000, str(output / "checkpoints"), "ppo")])
        model.save(output / "final_model")
        write_json(output / "training_summary.json", {
            "phase_environment_steps": model.num_timesteps,
            "total_environment_steps": offset + model.num_timesteps,
            "final_entropy_coefficient": model.ent_coef,
        })
        print(f"{condition}: finished {model.num_timesteps} training steps", flush=True)
        evaluate(model, output, label)
        if hashlib.sha256(parent.read_bytes()).hexdigest() != parent_hash:
            raise RuntimeError("The frozen Stay curriculum checkpoint changed during fine-tuning")
        archive(output, destination)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=PENALTY_BY_CONDITION)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--archive", type=Path, default=FROZEN)
    args = parser.parse_args()
    train(args.condition, args.run.resolve(), args.archive.resolve(), args.steps)


if __name__ == "__main__":
    main()

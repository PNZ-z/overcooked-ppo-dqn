"""Fine-tune PPO from the Stay curriculum using configurable training teammates."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from overcooked_ai_py.mdp.actions import Direction
from stable_baselines3 import PPO

from src.ppov2.archive import archive
from src.ppov2.train import ROOT
from src.ppov3.reward_shaping import PARENT_DIRECTORY, SEED, VALIDATION_SEEDS, ServingMetrics
from src.ppov3.reward_shaping import ServingYieldEnv, evaluate, evaluate_pairings
from src.ppov3.stay_curriculum import ONE_SOUP, REVIEW_POSES, display_path, evaluate as evaluate_stay, write_json
from src.ppov3.train import ENTROPY_HORIZON, ENV_CONFIG, ROLLOUT_STEPS, SHAPING_HORIZON, FineTuneEnv


GREEDY_BASELINE = 180.0
DEV_GREEDY_SEEDS = tuple(range(11_000, 11_008))
MIN_DEV_STAY_EPISODES = 5
MIX_CHECKPOINTS = {"rollouts": 98, "probe_every": 10, "early_probes": (5,)}
VARIANTS = {
    "mix": {**MIX_CHECKPOINTS, "primary_teammate": "greedy", "primary_probability": 0.70},
    "random": {**MIX_CHECKPOINTS, "primary_teammate": "random", "primary_probability": None},
    "st": {"primary_teammate": "greedy", "primary_probability": 1.0,
           "rollouts": 25, "probe_every": 5, "early_probes": (1, 3)},
}


class EpisodeTeammateEnv(ServingYieldEnv):
    """Draw the primary teammate or Stay once per episode using a separate RNG."""

    def __init__(self, primary_probability, *, primary_teammate="greedy"):
        if not 0.0 <= primary_probability <= 1.0:
            raise ValueError("Primary teammate probability must be between 0 and 1")
        super().__init__(**ENV_CONFIG, teammate=primary_teammate, penalty=0.0)
        self.primary_teammate = primary_teammate
        self.primary_probability = primary_probability
        self.teammate_draws = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.teammate_draws = np.random.default_rng(seed)
        draw = self.teammate_draws.random()
        self.teammate_policy = self.primary_teammate if draw < self.primary_probability else "stay"
        return super().reset(seed=seed, options=options)

    def step(self, action_index):
        obs, reward, terminated, truncated, info = super().step(action_index)
        if terminated or truncated:
            info["training_teammate"] = self.teammate_policy
        return obs, reward, terminated, truncated, info


class FineTuneMetrics(ServingMetrics):
    def __init__(self, output, offset, parent_transitions):
        super().__init__(output, offset)
        self.parent_transitions = parent_transitions

    @property
    def phase_steps(self):
        return self.num_timesteps - self.parent_transitions

    def _on_step(self):
        keep_training = super()._on_step()
        info = self.locals["infos"][0]
        if "training_teammate" in info:
            self.episodes[-1]["teammate"] = info["training_teammate"]
        return keep_training

    def _on_training_end(self):
        # Each train block ends before checkpoint validation. Keep collecting across blocks.
        pass

    def finish(self):
        super()._on_training_end()


def probe_checkpoint(model, stay_probe, label, steps):
    review_cases = [(pose, Direction.NORTH) for pose in REVIEW_POSES]
    stay = evaluate_stay(model, stay_probe, "empty", review_cases, label)
    stay_scores = [row["learner_sparse_reward"] for row in stay]
    stay_successes = sum(score >= ONE_SOUP for score in stay_scores)
    greedy = evaluate_pairings(model, label, teammates=("greedy",), seeds=DEV_GREEDY_SEEDS)
    greedy_mean = mean(row["sparse_reward"] for row in greedy)
    return {
        "steps": steps, "greedy_dev_mean": greedy_mean, "stay_standard": stay_scores[0],
        "stay_dev_scores": stay_scores, "stay_dev_successes": stay_successes,
        "stay_dev_passed": stay_scores[0] >= 2 * ONE_SOUP and stay_successes >= MIN_DEV_STAY_EPISODES,
    }


def checkpoint_rank(result):
    if result["stay_dev_passed"]:
        return True, result["greedy_dev_mean"], mean(result["stay_dev_scores"])
    return False, result["stay_dev_successes"], result["stay_standard"], result["greedy_dev_mean"]


def train(variant, output, destination, steps, *, primary_probability,
          parent_directory=PARENT_DIRECTORY, seed=SEED):
    if steps <= 0 or steps % ROLLOUT_STEPS:
        raise ValueError(f"--steps must be a positive multiple of {ROLLOUT_STEPS}")
    if not 0.0 <= primary_probability <= 1.0:
        raise ValueError("Primary teammate probability must be between 0 and 1")
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(1)
    settings = VARIANTS[variant]
    primary_teammate = settings["primary_teammate"]
    label = f"ppo_v3_5_{variant}"
    parent_directory = Path(parent_directory)
    parent = parent_directory / "final_model.zip"
    manifest = json.loads((parent_directory / "manifest.json").read_text(encoding="utf-8"))
    parent_digest = hashlib.sha256(parent.read_bytes()).hexdigest()
    if parent_digest != next(entry["sha256"] for entry in manifest["files"] if entry["file"] == parent.name):
        raise RuntimeError("The Stay curriculum checkpoint does not match its frozen manifest")
    parent_summary = json.loads((parent_directory / "training_summary.json").read_text(encoding="utf-8"))
    offset = parent_summary["total_environment_steps"]
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    checkpoint_rollouts = set(range(settings["probe_every"], steps // ROLLOUT_STEPS + 1,
                                    settings["probe_every"]))
    checkpoint_rollouts.update(probe for probe in settings["early_probes"] if probe * ROLLOUT_STEPS < steps)
    checkpoint_rollouts.add(steps // ROLLOUT_STEPS)
    probe_steps = [rollouts * ROLLOUT_STEPS for rollouts in sorted(checkpoint_rollouts)]
    write_json(output / "config.json", {
        **ENV_CONFIG, "algorithm": "ppo", "model_version": label, "seed": seed,
        "requested_environment_steps": steps, "probe_steps": probe_steps,
        "training_teammate_probabilities": {primary_teammate: primary_probability,
                                            "stay": round(1.0 - primary_probability, 10)},
        "greedy_probability": primary_probability if primary_teammate == "greedy" else 0.0,
        "serving_block_penalty_per_step": 0.0,
        "initialize_from": display_path(parent), "initialize_from_sha256": parent_digest,
        "environment_step_offset": offset, "greedy_baseline": GREEDY_BASELINE,
        "entropy_schedule": [0.2, 0.1, ENTROPY_HORIZON], "shaping_schedule": [1.0, 0.0, SHAPING_HORIZON],
        "development_greedy_seeds": DEV_GREEDY_SEEDS, "development_stay_poses": REVIEW_POSES,
        "minimum_development_stay_episodes": MIN_DEV_STAY_EPISODES,
        "evaluation_seeds": list(VALIDATION_SEEDS),
    })
    training = EpisodeTeammateEnv(primary_probability, primary_teammate=primary_teammate)
    stay_probe = FineTuneEnv(**ENV_CONFIG, teammate="stay", shaping_weight=0.0)
    try:
        model = PPO.load(parent, env=training, device="cpu", seed=seed, verbose=0)
        metrics = FineTuneMetrics(output, offset, model.num_timesteps)
        best = None
        trained = 0
        with (output / "checkpoint_validation.jsonl").open("x", encoding="utf-8") as stream:
            for next_probe in probe_steps:
                model.learn(next_probe - trained, reset_num_timesteps=False, callback=metrics)
                trained = model.num_timesteps - metrics.parent_transitions
                candidate = probe_checkpoint(model, stay_probe, label, trained)
                model.save(checkpoints / f"ppo_{trained}_steps")
                if best is None or checkpoint_rank(candidate) > checkpoint_rank(best):
                    best = candidate
                if candidate["stay_dev_passed"] and candidate["greedy_dev_mean"] > GREEDY_BASELINE:
                    games = evaluate_pairings(model, label, teammates=("greedy",))
                    candidate["greedy_validation_mean"] = mean(row["sparse_reward"] for row in games)
                record = json.dumps(candidate)
                stream.write(record + "\n")
                stream.flush()
                print(record, flush=True)
                if candidate.get("greedy_validation_mean", 0) > GREEDY_BASELINE:
                    best = candidate
                    break
        metrics.finish()

        selected = best["steps"]
        shutil.copyfile(checkpoints / f"ppo_{selected}_steps.zip", output / "final_model.zip")
        write_json(output / "training_summary.json", {
            "phase_environment_steps": trained, "selected_checkpoint_steps": selected,
            "total_environment_steps": offset + selected, "selection": best,
            "training_episodes_by_teammate": {
                teammate: sum(row["teammate"] == teammate for row in metrics.episodes)
                for teammate in (primary_teammate, "stay")
            },
        })
        print(f"{label}: completed {trained} steps, selected checkpoint at {selected}", flush=True)
        frozen_model = PPO.load(output / "final_model.zip", device="cpu")
        evaluate(frozen_model, output, label)
        if hashlib.sha256(parent.read_bytes()).hexdigest() != parent_digest:
            raise RuntimeError("The frozen Stay curriculum checkpoint changed during fine-tuning")
        archive(output, destination)
    finally:
        stay_probe.close()
        training.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--random-probability", type=float, choices=(0.7, 1.0),
                        help="Training probability of Random for the random variant")
    parser.add_argument("--parent", type=Path, default=PARENT_DIRECTORY,
                        help="Archived Stay curriculum directory with final_model.zip and manifest.json")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.variant == "random" and args.random_probability is None:
        parser.error("The random variant requires --random-probability 0.7 or 1.0")
    if args.variant != "random" and args.random_probability is not None:
        parser.error("--random-probability applies only to the random variant")
    settings = VARIANTS[args.variant]
    probability = args.random_probability if args.variant == "random" else settings["primary_probability"]
    if args.seed != SEED and (args.run is None or args.archive is None):
        parser.error("Pass --run and --archive explicitly for a non-default seed")
    run = args.run or ROOT / f"runs/ppo_v3_5_{args.variant}_seed0"
    archive_date = "11-29" if args.variant == "random" else "11-28"
    destination = args.archive or ROOT / f"frozen/v3.5-{args.variant}-{archive_date}"
    steps = args.steps if args.steps is not None else settings["rollouts"] * ROLLOUT_STEPS
    train(args.variant, run.resolve(), destination.resolve(), steps, primary_probability=probability,
          parent_directory=args.parent.resolve(), seed=args.seed)


if __name__ == "__main__":
    main()

"""Fine-tune the frozen PPO v3 self-play policy with a Stay teammate."""

import argparse
import csv
import hashlib
import json
from functools import partial
from pathlib import Path

import torch
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import SoupState
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.ppov2.archive import archive
from src.ppov2.evaluate import episode_row, summarize
from src.ppov2.train import ROOT, linear_coefficient
from src.ppov3.train import ENTROPY_HORIZON, ENV_CONFIG, FROZEN, ROLLOUT_STEPS, SHAPING_HORIZON


PARENT = FROZEN / "selfplay"
RUN = ROOT / "runs/ppo_v3_stay_curriculum_seed0"
DESTINATION = FROZEN / "stay_curriculum"
SEED = 0
BLOCK_STEPS = 8 * ROLLOUT_STEPS
MAX_STEPS = 196 * ROLLOUT_STEPS
PROBE_STEPS = 160
ONE_SOUP = 20
REVIEW_POSES = (
    ((1, 2), Direction.NORTH),
    ((3, 2), Direction.SOUTH),
    ((2, 1), Direction.NORTH),
    ((1, 1), Direction.WEST),
    ((2, 2), Direction.EAST),
    ((1, 2), Direction.SOUTH),
)
PREVIOUS_STAGE = {"ready": "holding", "two_onions": "ready", "empty": "two_onions"}
NEXT_STAGE = {"holding": "ready", "ready": "two_onions", "two_onions": "empty"}


def start_state(mdp, stage, pose, partner_orientation=Direction.NORTH):
    state = mdp.get_standard_start_state()
    learner, partner = state.players
    learner.update_pos_and_or(*pose)
    partner.update_pos_and_or(partner.position, partner_orientation)
    if stage == "holding":
        learner.set_object(SoupState.get_soup(learner.position, num_onions=3, finished=True))
    elif stage == "ready":
        pot, = mdp.get_pot_locations()
        state.add_object(SoupState.get_soup(pot, num_onions=3, finished=True))
    elif stage == "two_onions":
        pot, = mdp.get_pot_locations()
        state.add_object(SoupState.get_soup(pot, num_onions=2))
    elif stage != "empty":
        raise ValueError(f"Unknown curriculum stage: {stage}")
    return state


class CurriculumEnv(SingleAgentOvercookedEnv):
    def __init__(self):
        super().__init__(**ENV_CONFIG, teammate="stay")
        self.stage = "ready"
        self.review_stage = None
        self.base_env.start_state_fn = self.sample_start

    def sample_start(self):
        rng = self.np_random
        self.episode_stage = self.stage
        if self.review_stage is not None and rng.random() < 0.25:
            self.episode_stage = self.review_stage
        pose = REVIEW_POSES[0]
        if rng.random() < 0.5:
            pose = REVIEW_POSES[int(rng.integers(1, len(REVIEW_POSES)))]
        return start_state(self.base_env.mdp, self.episode_stage, pose)

    def step(self, action_index):
        obs, reward, terminated, truncated, info = super().step(action_index)
        if self.episode_stage != "empty" and info["sparse_r_by_agent"][0] >= ONE_SOUP:
            self.episode_finished = terminated = True
        return obs, reward, terminated, truncated, info


class ContinueSchedules(BaseCallback):
    def __init__(self, env, parent_steps, parent_transitions):
        super().__init__()
        self.env = env
        self.offset = parent_steps - parent_transitions

    def _on_rollout_start(self):
        step = self.num_timesteps + self.offset
        self.model.ent_coef = linear_coefficient(step, 0.2, 0.1, ENTROPY_HORIZON)
        self.env.set_shaping_weight(linear_coefficient(step, 1.0, 0.0, SHAPING_HORIZON))

    def _on_step(self):
        return True


def held_out_cases(mdp):
    partner_tile = mdp.start_player_positions[1]
    novel_poses = [
        (tile, direction)
        for tile in sorted(mdp.get_valid_player_positions()) if tile != partner_tile
        for direction in Direction.ALL_DIRECTIONS if (tile, direction) not in REVIEW_POSES
    ]
    # All cases keep the same free route to the kitchen stations. Vary the inactive
    # teammate's initial facing as well to get 20 starts disjoint from training.
    return [(pose, Direction.NORTH) for pose in novel_poses] + [
        (pose, Direction.SOUTH) for pose in REVIEW_POSES
    ]


def evaluate(model, env, stage, cases, label):
    rows = []
    interact = Action.ACTION_TO_INDEX[Action.INTERACT]
    limit = env.horizon if stage == "empty" else PROBE_STEPS
    for index, (pose, facing) in enumerate(cases):
        env.base_env.start_state_fn = partial(start_state, env.base_env.mdp, stage, pose, facing)
        seed = 10_000 + index
        obs, _ = env.reset(seed=seed)
        interactions = 0
        for _ in range(limit):
            action = int(model.predict(obs, deterministic=True)[0])
            interactions += int(action == interact)
            obs, _, done, truncated, info = env.step(action)
            if done or truncated or (limit != env.horizon and info["sparse_r_by_agent"][0] >= ONE_SOUP):
                break
        row = episode_row(env.base_env, label, "stay", seed, interactions)
        if row["teammate_sparse_reward"] != 0:
            raise RuntimeError("The Stay teammate earned a delivery reward")
        rows.append(row)
    return rows


def display_path(path):
    """Record a path relative to the repository when possible, otherwise absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)


def train(run, destination, max_steps, parent=PARENT, seed=SEED):
    if max_steps <= 0 or max_steps % ROLLOUT_STEPS:
        raise ValueError(f"--steps must be a positive multiple of {ROLLOUT_STEPS}")
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(1)
    parent = Path(parent)
    parent_path = parent / "final_model.zip"
    parent_hash = hashlib.sha256(parent_path.read_bytes()).hexdigest()
    parent_summary = json.loads((parent / "training_summary.json").read_text(encoding="utf-8"))
    parent_steps = parent_summary["total_environment_steps"]
    run.mkdir(parents=True, exist_ok=False)
    training = CurriculumEnv()
    probe = SingleAgentOvercookedEnv(**ENV_CONFIG, teammate="stay", shaping_weight=0.0)
    try:
        model = PPO.load(parent_path, env=training, device="cpu", seed=seed)
        parent_transitions = model.num_timesteps
        schedule = ContinueSchedules(training, parent_steps, parent_transitions)
        review = [(pose, Direction.NORTH) for pose in REVIEW_POSES]
        holdout = held_out_cases(probe.base_env.mdp)
        write_json(run / "config.json", {
            **ENV_CONFIG, "model_version": "v3_stay_curriculum", "algorithm": "ppo",
            "seed": seed, "teammate": "stay", "requested_environment_steps": max_steps,
            "initialize_from": display_path(parent_path), "initialize_from_sha256": parent_hash,
            "environment_step_offset": parent_steps, "block_steps": BLOCK_STEPS,
            "entropy_schedule": [0.2, 0.1, ENTROPY_HORIZON],
            "shaping_schedule": [1.0, 0.0, SHAPING_HORIZON],
            "stage_order": ["ready", "two_onions", "empty"], "fallback_stage": "holding",
            "review_poses": REVIEW_POSES, "held_out_cases": holdout,
        })
        baseline = evaluate(model, probe, "empty", review[:1] + holdout, "v3_selfplay_parent")
        trained_steps = 0
        ready_blocks = 0
        used_fallback = False
        review_passed = False
        with (run / "curriculum_progress.jsonl").open("x", encoding="utf-8") as progress:
            while trained_steps < max_steps:
                stage = training.stage
                block = min(BLOCK_STEPS, max_steps - trained_steps)
                model.learn(block, reset_num_timesteps=False, callback=schedule)
                trained_steps = model.num_timesteps - parent_transitions
                rows = evaluate(model, probe, stage, review, "v3_stay_curriculum")
                scores = [row["learner_sparse_reward"] for row in rows]
                successes = sum(score >= ONE_SOUP for score in scores)
                passed = successes >= 5 and scores[0] >= ONE_SOUP
                next_stage = stage
                if stage == "empty":
                    review_passed = successes == len(review) and scores[0] >= 2 * ONE_SOUP
                    passed = review_passed
                elif passed:
                    next_stage = NEXT_STAGE[stage]
                elif stage == "ready" and not used_fallback:
                    ready_blocks += 1
                    if ready_blocks == 2:
                        next_stage = "holding"
                        used_fallback = True
                event = {"stage": stage, "steps": trained_steps, "review_scores": scores,
                         "passed": passed, "next_stage": next_stage}
                line = json.dumps(event)
                progress.write(line + "\n")
                progress.flush()
                print(line, flush=True)
                model.save(run / "latest_model")
                if review_passed:
                    break
                if next_stage != stage:
                    training.stage = next_stage
                    training.review_stage = stage if PREVIOUS_STAGE.get(next_stage) == stage else None
                    model.set_env(model.get_env())

        final = evaluate(model, probe, "empty", review[:1] + holdout, "v3_stay_curriculum")
        held_out_successes = sum(row["learner_sparse_reward"] >= ONE_SOUP for row in final[1:])
        standard_score = final[0]["learner_sparse_reward"]
        assessment = {
            "standard_score": standard_score,
            "required_standard_score": 2 * ONE_SOUP,
            "held_out_successes": held_out_successes,
            "held_out_episodes": len(holdout),
            "required_held_out_successes": 18,
            "passed": standard_score >= 2 * ONE_SOUP and held_out_successes >= 18,
        }
        if hashlib.sha256(parent_path.read_bytes()).hexdigest() != parent_hash:
            raise RuntimeError("The frozen self-play checkpoint changed during training")
        model.save(run / "final_model")
        with (run / "evaluation.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["start", *final[0]])
            writer.writeheader()
            for group in (baseline, final):
                for i, row in enumerate(group):
                    writer.writerow({"start": "standard" if i == 0 else "held_out", **row})
        write_json(run / "comparison.json", summarize(baseline + final))
        write_json(run / "assessment.json", assessment)
        write_json(run / "training_summary.json", {
            "phase_environment_steps": trained_steps, "total_environment_steps": parent_steps + trained_steps,
            "used_holding_fallback": used_fallback, "last_trained_stage": stage,
            "development_gate_passed": review_passed,
        })
        print(json.dumps(assessment), flush=True)
        archive(run, destination)
    finally:
        probe.close()
        training.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--archive", type=Path, default=DESTINATION)
    parser.add_argument("--steps", type=int, default=MAX_STEPS)
    parser.add_argument("--parent", type=Path, default=PARENT,
                        help="Directory holding the self-play final_model.zip and training_summary.json")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train(args.run.resolve(), args.archive.resolve(), args.steps, args.parent.resolve(), args.seed)


if __name__ == "__main__":
    main()

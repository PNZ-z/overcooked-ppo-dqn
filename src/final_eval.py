"""Final PPO vs DQN robustness test on frozen weights.

Implements docs/experiments/2026-12-09_final_robustness_protocol.md: every agent plays
player 0 from the standard cramped_room start against each teammate, deterministic
actions, 400 steps, no further training. Two reference policies run on the same seeds:
the floor (player 0 stays still) and the ceiling (the rule-based teacher used for DQN
demonstrations). Each row of episodes.csv is one game; floor, ceiling and the
normalized score are filled in for every agent row.

Run from the repository root:

    uv run python -B -m src.final_eval --output runs/final_eval/test
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import time

from overcooked_ai_py.mdp.actions import Action

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.env.teammates import GREEDY_WAIT_PROBABILITIES
from src.ppov2.train import EVENTS, ROOT


LAYOUT = "cramped_room"
HORIZON = 400
TEST_SEEDS = range(20_000, 20_500)
TEAMMATES = ("greedy", "stay", "random", *GREEDY_WAIT_PROBABILITIES)
STAY = Action.ACTION_TO_INDEX[Action.STAY]
INTERACT = Action.ACTION_TO_INDEX[Action.INTERACT]

PPO_CONDITION = "selfplay > stay_curriculum > random70_stay30"
DQN_CONDITION = "teacher_demos_greedy_stay_random"
# Teammates each algorithm met while training (protocol section 4).
SEEN = {"ppo": {"stay", "random"}, "dqn": {"greedy", "stay", "random"}}

AGENTS = {
    "ppo_s0": ("ppo", 0, "frozen/v3.5-random-11-29/final_model.zip"),
    "ppo_s1": ("ppo", 1, "frozen/v3.5-random-seed1/final_model.zip"),
    "ppo_s2": ("ppo", 2, "frozen/v3.5-random-seed2/final_model.zip"),
    # All three DQN seeds are retrained with the committed learned_train.py (protocol change log).
    "dqn_s13": ("dqn", 13, "frozen/dqn-coordination-seed13/model.pt"),
    "dqn_s37": ("dqn", 37, "frozen/dqn-coordination-seed37/model.pt"),
    "dqn_s101": ("dqn", 101, "frozen/dqn-coordination-seed101/model.pt"),
    # Supplementary: the DQN author's released seed-101 weights, trained by an earlier,
    # uncommitted revision of learned_train.py. Reported beside the main comparison only.
    "dqn_s101_release": ("dqn", 101, "frozen/dqn-coordination/model.pt"),
}
REFERENCES = {"floor": ("reference", None, None), "ceiling": ("reference", None, None)}


class PPOAgent:
    def __init__(self, path):
        from stable_baselines3 import PPO
        from stable_baselines3.common.utils import check_for_correct_spaces

        config = json.loads(path.with_name("config.json").read_text(encoding="utf-8"))
        if (config["layout"], config["horizon"]) != (LAYOUT, HORIZON):
            raise ValueError(f"{path} was trained on {config['layout']}/{config['horizon']}")
        self.model = PPO.load(path, device="cpu")
        probe = SingleAgentOvercookedEnv(layout=LAYOUT, horizon=HORIZON, teammate="stay")
        try:
            check_for_correct_spaces(probe, self.model.observation_space, self.model.action_space)
        finally:
            probe.close()

    def act(self, env, obs):
        return int(self.model.predict(obs, deterministic=True)[0])


class DQNAgent:
    def __init__(self, path):
        from src.DQN.learned_policy import LearnedPolicy

        self.policy = LearnedPolicy.load(path)

    def act(self, env, obs):
        return int(self.policy.act(env.base_env.state))


class FloorAgent:
    def act(self, env, obs):
        return STAY


class CeilingAgent:
    def __init__(self):
        from src.DQN.learned_policy import snapshot
        from src.DQN.learned_train import teacher

        self.snapshot, self.teacher = snapshot, teacher

    def act(self, env, obs):
        return int(self.teacher(self.snapshot(env.base_env.state)))


def build_agent(algorithm, path, name):
    if algorithm == "ppo":
        return PPOAgent(path)
    if algorithm == "dqn":
        return DQNAgent(path)
    return FloorAgent() if name == "floor" else CeilingAgent()


def play(env, agent, seed):
    obs, _ = env.reset(seed=seed)
    interactions = 0
    done = truncated = False
    while not (done or truncated):
        action = agent.act(env, obs)
        interactions += action == INTERACT
        obs, _, done, truncated, _ = env.step(action)
    if not done or truncated or env.base_env.state.timestep != HORIZON:
        raise RuntimeError(f"Seed {seed} did not end at the {HORIZON}-step horizon")
    stats = env.base_env.game_stats
    scores = [int(points) for points in stats["cumulative_sparse_rewards_by_agent"]]
    row = {"steps": int(env.base_env.state.timestep), "team_score": sum(scores),
           "learner_score": scores[0], "teammate_score": scores[1],
           "learner_interact_actions": int(interactions)}
    for index, role in enumerate(("learner", "teammate")):
        row.update({f"{role}_{event}": len(stats[event][index]) for event in EVENTS})
    row["teammate_forced_waits"] = getattr(env.teammate, "forced_waits", None)
    return row


def run_job(job):
    """Play every seed of one agent with one teammate. Runs in a worker process."""
    import torch

    torch.set_num_threads(1)
    name, algorithm, path, teammate, seeds = job
    agent = build_agent(algorithm, Path(path) if path else None, name)
    env = SingleAgentOvercookedEnv(layout=LAYOUT, horizon=HORIZON, shaping_weight=0.0, teammate=teammate)
    try:
        if teammate == "stay":
            # Nothing random remains with a Stay teammate. Keep one game and confirm a second matches.
            first, second = (play(env, agent, seed) for seed in seeds[:2])
            if first != second:
                raise RuntimeError(f"{name} with Stay differs between seeds {seeds[0]} and {seeds[1]}")
            return name, teammate, [(seeds[0], first)]
        return name, teammate, [(seed, play(env, agent, seed)) for seed in seeds]
    finally:
        env.close()


def git_state():
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "src"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="New directory for episodes.csv and run.json")
    parser.add_argument("--agents", nargs="+", choices=tuple(AGENTS), default=list(AGENTS))
    parser.add_argument("--teammates", nargs="+", choices=TEAMMATES, default=list(TEAMMATES))
    parser.add_argument("--first-seed", type=int, default=TEST_SEEDS.start)
    parser.add_argument("--episodes", type=int, default=len(TEST_SEEDS))
    parser.add_argument("--frozen-root", type=Path, default=ROOT,
                        help="Directory that holds frozen/ (defaults to the repository root)")
    parser.add_argument("--no-references", action="store_true", help="Skip the floor and ceiling games")
    parser.add_argument("--allow-nontest", action="store_true",
                        help="Permit seeds outside 20000-20499, for consistency checks only")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    if args.episodes < 2:
        parser.error("--episodes must be at least 2 (Stay games are checked on two seeds)")
    in_test = all(seed in TEST_SEEDS for seed in seeds)
    if not in_test and not args.allow_nontest:
        parser.error("Seeds outside 20000-20499 are not the final test split; pass --allow-nontest for checks")
    agents = {}
    missing = []
    for name in args.agents:
        algorithm, training_seed, relative = AGENTS[name]
        path = (args.frozen_root / relative).resolve()
        if path.is_file():
            agents[name] = (algorithm, training_seed, path)
        else:
            missing.append(f"{name}: {path}")
    if missing:
        parser.error("Missing weights (train them first or drop them from --agents):\n  " + "\n  ".join(missing))
    if not args.no_references:
        agents.update({name: (algorithm, seed, None) for name, (algorithm, seed, _) in REFERENCES.items()})

    args.output.mkdir(parents=True, exist_ok=False)
    digests = {name: sha256(path.read_bytes()).hexdigest() for name, (_, _, path) in agents.items() if path}
    jobs = [(name, algorithm, str(path) if path else None, teammate, seeds)
            for name, (algorithm, _, path) in agents.items() for teammate in args.teammates]
    started = time.time()
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, teammate, games in pool.map(run_job, jobs):
            results[name, teammate] = games
            scores = [row["team_score"] for _, row in games]
            print(f"{name:9} {teammate:14} games {len(games):3}  team mean {sum(scores) / len(scores):7.2f}"
                  f"  [{time.time() - started:6.0f}s]", flush=True)
    for name, (_, _, path) in agents.items():
        if path and sha256(path.read_bytes()).hexdigest() != digests[name]:
            raise RuntimeError(f"{path} changed during the evaluation")

    floor = {(teammate, seed): row["team_score"] for (name, teammate), games in results.items()
             if name == "floor" for seed, row in games}
    ceiling = {(teammate, seed): row["team_score"] for (name, teammate), games in results.items()
               if name == "ceiling" for seed, row in games}
    rows = []
    for name, (algorithm, training_seed, path) in agents.items():
        for teammate in args.teammates:
            for seed, game in results[name, teammate]:
                low, high = floor.get((teammate, seed)), ceiling.get((teammate, seed))
                normalized = None
                if low is not None and high is not None and high != low:
                    normalized = (game["team_score"] - low) / (high - low)
                rows.append({
                    "algorithm": algorithm, "agent": name, "training_seed": training_seed,
                    "train_condition": {"ppo": PPO_CONDITION, "dqn": DQN_CONDITION}.get(algorithm, name),
                    "weights_sha256": digests.get(name), "teammate": teammate,
                    "wait_probability": GREEDY_WAIT_PROBABILITIES.get(teammate),
                    "seen_in_training": (teammate in SEEN[algorithm]) if algorithm in SEEN else None,
                    "test_seed": seed, "split": "test" if in_test else "check",
                    "deterministic_single_game": teammate == "stay",
                    **game, "floor_score": low, "ceiling_score": high, "normalized_score": normalized,
                })
    with (args.output / "episodes.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    run = {
        "protocol": "docs/experiments/2026-12-09_final_robustness_protocol.md",
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "layout": LAYOUT, "horizon": HORIZON, "start": "standard", "deterministic_actions": True,
        "seeds": [seeds[0], seeds[-1]], "split": "test" if in_test else "check",
        "teammates": args.teammates, "wait_probabilities": GREEDY_WAIT_PROBABILITIES,
        "agents": {name: {"algorithm": algorithm, "training_seed": seed,
                          "file": str(path) if path else None, "sha256": digests.get(name)}
                   for name, (algorithm, seed, path) in agents.items()},
        "seen_in_training": {k: sorted(v) for k, v in SEEN.items()},
        "episodes_written": len(rows), "elapsed_seconds": round(time.time() - started, 1),
        "git": git_state(),
        "versions": {name: version(name) for name in ("overcooked-ai", "stable-baselines3", "torch", "numpy")},
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} games to {args.output / 'episodes.csv'}", flush=True)


if __name__ == "__main__":
    main()

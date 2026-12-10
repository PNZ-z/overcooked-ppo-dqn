"""Where do learners stand still? Per-game freeze statistics on final test seeds.

A freeze is a stretch of at least FREEZE_STEPS consecutive steps in which player 0 keeps
the same position, orientation and held object. For each freeze we record whether it
began with the learner holding an onion while the pot already held three onions, the
state behind most PPO stalls with slow Greedy (protocol, PPO failure-mode section).

Run from the repository root after src.final_eval; it re-plays the same games and checks
every team score against episodes.csv:

    uv run python -B -m src.freeze_analysis --episodes-csv docs/experiments/final/episodes.csv \
        --output docs/experiments/final/freezes.csv
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.final_eval import AGENTS, HORIZON, LAYOUT, ROOT, build_agent


FREEZE_STEPS = 30
DEFAULT_AGENTS = ("ppo_s0", "ppo_s1", "ppo_s2", "dqn_s13", "dqn_s37", "dqn_s101")
DEFAULT_TEAMMATES = ("random", "greedy", "greedy_wait25", "greedy_wait50", "greedy_wait75")


def pot_full(state):
    return any(len(getattr(item, "ingredients", ())) == 3 for item in state.objects.values())


def freezes(keys, onion_full):
    """Return (frozen steps, freeze count, freezes that began holding an onion at a full pot)."""
    steps = count = stuck_onion = 0
    start = 0
    for end in range(1, len(keys) + 1):
        if end == len(keys) or keys[end] != keys[start]:
            if end - start >= FREEZE_STEPS:
                steps += end - start
                count += 1
                stuck_onion += onion_full[start]
            start = end
    return steps, count, stuck_onion


def run_job(job):
    import torch

    torch.set_num_threads(1)
    name, path, teammate, seeds = job
    algorithm = AGENTS[name][0]
    agent = build_agent(algorithm, Path(path), name)
    env = SingleAgentOvercookedEnv(layout=LAYOUT, horizon=HORIZON, shaping_weight=0.0, teammate=teammate)
    rows = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            keys, onion_full = [], []
            done = truncated = False
            while not (done or truncated):
                obs, _, done, truncated, _ = env.step(agent.act(env, obs))
                state = env.base_env.state
                learner = state.players[0]
                held = learner.held_object.name if learner.held_object else None
                keys.append((learner.position, learner.orientation, held))
                onion_full.append(held == "onion" and pot_full(state))
            steps, count, stuck_onion = freezes(keys, onion_full)
            rows.append({"agent": name, "algorithm": algorithm, "training_seed": AGENTS[name][1],
                         "teammate": teammate, "test_seed": seed,
                         "team_score": int(sum(env.base_env.game_stats["cumulative_sparse_rewards_by_agent"])),
                         "frozen_steps": steps, "frozen_share": steps / len(keys), "freezes": count,
                         "freezes_onion_at_full_pot": stuck_onion})
    finally:
        env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes-csv", type=Path, required=True, help="final_eval output to check scores against")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agents", nargs="+", choices=tuple(AGENTS), default=list(DEFAULT_AGENTS))
    parser.add_argument("--teammates", nargs="+", default=list(DEFAULT_TEAMMATES))
    parser.add_argument("--first-seed", type=int, default=20_000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--frozen-root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    reference = {(row["agent"], row["teammate"], int(row["test_seed"])): int(row["team_score"])
                 for row in csv.DictReader(args.episodes_csv.open(encoding="utf-8"))}
    seeds = list(range(args.first_seed, args.first_seed + args.episodes))
    jobs = [(name, str((args.frozen_root / AGENTS[name][2]).resolve()), teammate, seeds)
            for name in args.agents for teammate in args.teammates]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_job, jobs):
            rows.extend(result)
            first = result[0]
            share = sum(row["frozen_share"] for row in result) / len(result)
            print(f"{first['agent']:9} {first['teammate']:14} frozen share {share:.2f}", flush=True)
    mismatched = [row for row in rows if reference.get((row["agent"], row["teammate"], row["test_seed"])) != row["team_score"]]
    if mismatched:
        raise RuntimeError(f"{len(mismatched)} games do not match {args.episodes_csv}, e.g. {mismatched[0]}")
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} games to {args.output}; all team scores match {args.episodes_csv}")


if __name__ == "__main__":
    main()

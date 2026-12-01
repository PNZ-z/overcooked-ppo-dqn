"""Evaluate one frozen state-based DQN on historical starts and unseen seeds."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, pstdev

import torch
from overcooked_ai_py.mdp.actions import Action, Direction

from src.DQN.experiments.solo_curriculum import POT
from src.DQN.experiments.soup_pickup_varied import CASES
from src.DQN.rewards import DQNRewardEnv
from src.ppov2.train import EVENTS


FROZEN = Path("frozen/dqn-coordination")
PARTNERS = ("greedy", "stay", "random")
SUITES = {
    "varied": (10000, 20),      # Same case/seed pairs as cooperation_step_3000.csv.
    "standard": (10000, 20),    # Same standard positions as PPO 3.5-random.
    "test": (20000, 50),        # Project's final standard-start test split.
    "slow": (20000, 50),        # Untrained, intermittently moving GreedyWait50.
}


class ReplayKitchen(DQNRewardEnv):
    def advance_joint_action(self, joint_action, joint_infos=None):
        self.last_actions = [Action.ACTION_TO_INDEX[a] for a in joint_action]
        return super().advance_joint_action(joint_action, joint_infos)


def load_policy(kind, checkpoint):
    if kind == "learned":
        from src.DQN.learned_policy import LearnedPolicy
        policy = LearnedPolicy.load(checkpoint)
        return policy.reset, policy.act
    if kind == "coord":
        from src.DQN.coord_policy import CoordPolicy
        policy = CoordPolicy.load(checkpoint)
        return policy.reset, policy.action
    raise ValueError(f"Unknown policy {kind!r}")


def play(env, reset, act, suite, seed, case, *, capture=False):
    env.reset(seed=seed)
    state = env.base_env.state
    if case is not None:
        state.players[0].update_pos_and_or(case[:2], CASES[case])
    assert not state.objects and all(not p.has_object() for p in state.players)
    blue = state.players[0]
    start_x, start_y = blue.position
    facing = Direction.DIRECTION_TO_NAME[blue.orientation][0]
    reset()
    scores = [0, 0]
    delivery_steps = [[], []]
    pot_actors = set()
    shared_full_pots = 0
    scoops = [0, 0]
    partial_scoops = [0, 0]
    frames = []
    if capture:
        frames.append(dict(state=state.to_dict(), actions=None, events=[[], []], score=scores.copy()))
    for step in range(1, env.horizon + 1):
        previous_state = env.base_env.state
        old_pot = previous_state.objects.get(POT)
        _, _, done, truncated, info = env.step(int(act(env.base_env.state)))
        state = env.base_env.state
        pot = state.objects.get(POT)
        stats = env.base_env.game_stats
        for i, ticks in enumerate(stats["potting_onion"]):
            if ticks and ticks[-1] == step - 1:
                pot_actors.add(i)
                if len(pot.ingredients) == 3 and len(pot_actors) == 2:
                    shared_full_pots += 1
        if old_pot is not None and pot is None:
            # The single access tile prevents simultaneous plating and refilling.
            i, = [j for j, (before, after) in enumerate(zip(previous_state.players, state.players))
                  if before.has_object() and before.get_object().name == "dish"
                  and after.has_object() and after.get_object().name == "soup"]
            scoops[i] += 1
            partial_scoops[i] += int(len(old_pot.ingredients) < 3)
            pot_actors.clear()
        for i, points in enumerate(info["sparse_r_by_agent"]):
            if points:
                assert points == 20
                scores[i] += int(points)
                delivery_steps[i].append(step)
        if capture:
            events = [[k for k in EVENTS if stats[k][i] and stats[k][i][-1] == step - 1]
                      for i in range(2)]
            if info["learner_cooking_started"]:
                events[0].append("ignite")
            frames.append(dict(state=env.base_env.state.to_dict(), actions=env.last_actions,
                               events=events, score=scores.copy()))
        if done or truncated:
            break
    assert step == env.horizon == 400 and done and not truncated
    metrics = info["contributions"]
    row = dict(suite=suite, green_policy=env.teammate_policy, seed=seed, blue_start_x=start_x,
               blue_start_y=start_y, blue_start_facing=facing, steps=step, team_points=sum(scores))
    for i, (color, role) in enumerate((("blue", "learner"), ("green", "teammate"))):
        assert scores[i] == metrics[f"{role}_sparse_reward"] == 20 * len(delivery_steps[i])
        row.update({f"{color}_points": scores[i],
                    f"{color}_scored_deliveries": len(delivery_steps[i]),
                    f"{color}_onions_potted": metrics[f"{role}_potting_onion"],
                    f"{color}_dish_pickups": metrics[f"{role}_dish_pickup"],
                    f"{color}_soup_pickups": metrics[f"{role}_soup_pickup"],
                    f"{color}_pot_scoops": scoops[i],
                    f"{color}_partial_pot_scoops": partial_scoops[i]})
    row["blue_ignitions"] = info["learner_cooking_starts"]
    row["blue_seventh_delivery_step"] = delivery_steps[0][6] if len(delivery_steps[0]) >= 7 else None
    row["mixed_ingredient_full_pots"] = shared_full_pots
    return row, frames


def run(kind, checkpoint, suites, output=None, trace_seed=None, trace_suite="varied"):
    first, count = SUITES[trace_suite]
    if trace_seed is not None and (output is None or trace_suite not in suites or
                                   trace_seed not in range(first, first + count)):
        raise ValueError("--trace-seed needs --output and a seed from the selected --trace-suite")
    torch.set_num_threads(1)
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    reset, act = load_policy(kind, checkpoint)
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
    rows = []
    cases = list(CASES)
    for partner in (*PARTNERS, "greedy_wait50"):
        relevant = [suite for suite in suites if (suite == "slow") == (partner == "greedy_wait50")]
        if not relevant:
            continue
        env = ReplayKitchen(layout="cramped_room", horizon=400, shaping_weight=0.0, teammate=partner)
        try:
            for suite in relevant:
                first, count = SUITES[suite]
                results = []
                for idx in range(count):
                    seed = first + idx
                    case = cases[idx] if suite == "varied" else None
                    capture = suite == trace_suite and trace_seed == seed
                    row, frames = play(env, reset, act, suite, seed, case, capture=capture)
                    if capture:
                        trace = dict(layout="cramped_room", model=kind, sha256=digest, episode=row, frames=frames)
                        (output / f"{partner}_{seed}.json").write_text(
                            json.dumps(trace, separators=(",", ":")), encoding="utf-8")
                    results.append(row)
                rows.extend(results)
                points = [r["team_points"] for r in results]
                print(f"{suite:8} {partner:6}  mean {mean(points):6.2f}  sd {pstdev(points):5.2f}"
                      f"  scored {sum(x > 0 for x in points)}/{count}"
                      f"  blue onions {sum(r['blue_onions_potted'] for r in results)}"
                      f"  blue deliveries {sum(r['blue_scored_deliveries'] for r in results)}", flush=True)
        finally:
            env.close()
    assert digest == sha256(checkpoint.read_bytes()).hexdigest()
    if output is not None:
        with (output / "episodes.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output / "run.json").write_text(json.dumps(dict(policy=kind, sha256=digest, suites=suites,
            layout="cramped_room", horizon=400, players=["blue", "green"], episodes=len(rows)),
            indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="+", choices=tuple(SUITES), default=list(SUITES))
    parser.add_argument("--output", type=Path, help="New directory for per-game CSV and optional traces")
    parser.add_argument("--trace-seed", type=int, help="Capture one complete game per applicable partner")
    parser.add_argument("--trace-suite", choices=tuple(SUITES), default="varied")
    parser.add_argument("--kind", choices=("learned", "coord"), help="Override the frozen release policy")
    parser.add_argument("--checkpoint", type=Path, help="Override the frozen release weights")
    args = parser.parse_args()
    if bool(args.kind) != bool(args.checkpoint):
        parser.error("--kind and --checkpoint go together")
    kind, path = args.kind, args.checkpoint
    if path is None:
        manifest = json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))
        kind, path = manifest["kind"], FROZEN / manifest["file"]
        if sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
            raise ValueError("Frozen checkpoint checksum differs from the release manifest")
    run(kind, path, args.suites, args.output, args.trace_seed, args.trace_suite)


if __name__ == "__main__":
    main()

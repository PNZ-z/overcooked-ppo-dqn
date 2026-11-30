"""Evaluate the three frozen DQNs with moving partners and a shared-state router."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from overcooked_ai_py.mdp.actions import Action
from stable_baselines3 import DQN

from src.DQN.experiments.soup_preparation import (
    CASES, DELIVERY_MODEL, HELD_OUT, IGNITION_MODEL, POT, CookingKitchen,
)
from src.DQN.experiments.soup_preparation_mixed import ROOT
from src.ppov2.train import EVENTS


MODELS = {"preparation": ROOT / "step_3000.zip", "ignition": IGNITION_MODEL, "delivery": DELIVERY_MODEL}
OUTPUT = ROOT / "cooperation_step_3000.json"


def selected_phase(pot, blue_item):
    if blue_item == "soup" or (pot is not None and (pot.is_cooking or pot.is_ready)):
        return "delivery"
    if pot is not None and len(pot.ingredients) == 3:
        return "ignition"
    return "preparation"


def evaluate(models, teammate, case, seed):
    env = CookingKitchen(((*case, True),), teammate=teammate)
    try:
        env.reset(seed=seed)
        env.base_env.state.objects.pop(POT)
        obs = env.encode_observation()
        assert all(not player.has_object() for player in env.base_env.state.players)
        trace = []
        for step in range(env.horizon):
            state = env.base_env.state
            blue = state.players[0]
            blue_item = blue.get_object().name if blue.has_object() else None
            phase = selected_phase(state.objects.get(POT), blue_item) if models else "stay"
            if models:
                action = int(models[phase].predict(obs, deterministic=True)[0])
            else:
                action = Action.ACTION_TO_INDEX[Action.STAY]
            obs, _, done, truncated, info = env.step(action)
            next_state = env.base_env.state
            stats = env.base_env.game_stats
            events = [
                [name for name in EVENTS if stats[name][i] and stats[name][i][-1] == step]
                for i in (0, 1)
            ]
            pot = next_state.objects.get(POT)
            trace.append(dict(step=step + 1, phase=phase, action=Action.INDEX_TO_ACTION[action],
                              pot_onions=len(pot.ingredients) if pot is not None else 0,
                              positions=next_state.player_positions, events=events,
                              scores=[float(score) for score in info["sparse_r_by_agent"]]))
            if done or truncated:
                break
        assert len(trace) == 400
        metrics = info["contributions"]
        for index, role in enumerate(("learner", "teammate")):
            assert all(sum(event in row["events"][index] for row in trace) == metrics[f"{role}_{event}"]
                       for event in EVENTS)
            assert sum(row["scores"][index] for row in trace) == metrics[f"{role}_sparse_reward"]
        return dict(case=case, seed=seed, held_out=case in HELD_OUT, metrics=metrics, trace=trace)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    if output.exists():
        parser.error(f"Output already exists: {output}")
    checksums = {key: sha256(path.read_bytes()).hexdigest() for key, path in MODELS.items()}
    models = {key: DQN.load(path, device="cpu") for key, path in MODELS.items()}
    groups = {}
    for label, policies, teammate in (("dqn_greedy", models, "greedy"),
                                      ("dqn_random", models, "random"),
                                      ("dqn_stay", models, "stay"),
                                      ("stay_greedy", None, "greedy")):
        rows = [evaluate(policies, teammate, case, seed) for seed, case in enumerate(CASES, 10000)]
        groups[label] = rows
        print(label, {key: sum(row["metrics"][key] for row in rows)
                      for key in ("learner_sparse_reward", "teammate_sparse_reward", "learner_potting_onion",
                                  "teammate_potting_onion", "learner_soup_pickup", "teammate_soup_pickup")},
              flush=True)
    assert checksums == {key: sha256(path.read_bytes()).hexdigest() for key, path in MODELS.items()}
    with output.open("x", encoding="utf-8") as stream:
        json.dump(dict(models={key: str(path) for key, path in MODELS.items()}, sha256=checksums,
                       horizon=400, groups=groups), stream, separators=(",", ":"))
    print(output, flush=True)


if __name__ == "__main__":
    main()

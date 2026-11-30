"""Rehearse only west-facing ignition and test the frozen two-policy handoff."""

import json

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from src.DQN.experiments.soup_handoff import DELIVERY_MODEL, IGNITION_MODEL, roll_out
from src.DQN.experiments.soup_ignite import FRESH_ROOT, LIMIT, STEPS, IgnitionChecks, IgnitionKitchen
from src.DQN.experiments.soup_pickup_varied import CASES


ROOT = FRESH_ROOT.with_name("dqn_soup_ignite_west_seed0")
WEST = (2, 1, "W", True)


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    env = Monitor(IgnitionKitchen(WEST), str(ROOT / "train.monitor.csv"), info_keywords=("first_fire",))
    evaluation = IgnitionKitchen(WEST)
    try:
        model = DQN.load(IGNITION_MODEL, env=env, device="cpu", seed=0, exploration_initial_eps=0.3)
        checks = IgnitionChecks(evaluation, ROOT)
        initial = model._n_updates
        model.learn(STEPS, callback=checks)
        assert sorted(checks.rows) == list(range(0, STEPS + 1, 1000))
        assert model._n_updates - initial == 1484
        model.save(ROOT / "final_model")
    finally:
        env.close()
        evaluation.close()
    delivery = DQN.load(DELIVERY_MODEL, device="cpu")
    results = {}
    for step in checks.rows:
        ignition = DQN.load(ROOT / f"step_{step}.zip", device="cpu")
        results[step] = rows = []
        for case in CASES:
            summary, _ = roll_out(ignition, delivery, (*case, True))
            rows.append(dict(case=case, **summary))
        print(step, "west", next(row for row in rows if row["case"] == WEST[:3]),
              "counts", [sum(row[key] is not None for row in rows)
                         for key in ("fire", "dish", "pickup", "delivery")], flush=True)
    (ROOT / "handoff_validation.json").write_text(json.dumps(results, indent=2))
    config = dict(algorithm="dqn", layout="cramped_room", horizon=LIMIT, teammate="stay", seed=0,
                  parent=str(IGNITION_MODEL), delivery_model=str(DELIVERY_MODEL),
                  train_start=WEST, training_steps=STEPS, cooking_start_bonus=1)
    (ROOT / "config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()

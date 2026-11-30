"""Train from varied empty-handed starts and evaluate fixed held-out starts."""

import json

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.DQN.experiments.dish_recovery import evaluate
from src.DQN.experiments.solo_curriculum import DIRECTIONS, POSITIONS
from src.DQN.experiments.soup_pickup import DISPENSER, DISPENSER_ROOT, SoupPickupKitchen


ROOT = DISPENSER_ROOT.with_name("dqn_soup_pickup_varied_seed0")
PARENT = DISPENSER_ROOT / "step_5000.zip"
CASES = {(x, y, label): facing for x, y in POSITIONS for label, facing in zip("NSEW", DIRECTIONS)}
SUCCESS = ((1, 2, "S"), (1, 1, "N"), (1, 2, "E"), (1, 1, "S"), (2, 1, "S"),
           (1, 1, "E"), (2, 2, "E"), (1, 1, "W"), (1, 2, "W"))
FAILURE = ((1, 2, "N"), (2, 2, "N"), (3, 2, "S"), (2, 1, "N"), (3, 2, "E"), (2, 2, "W"))
HELD_OUT = ((2, 1, "E"), (2, 1, "W"), (2, 2, "S"), (3, 2, "N"), (3, 2, "W"))
TRAIN = (SUCCESS[0], FAILURE[0], SUCCESS[1], FAILURE[1], SUCCESS[2], FAILURE[2],
         SUCCESS[3], FAILURE[3], SUCCESS[4], FAILURE[4], SUCCESS[5], FAILURE[5], *SUCCESS[6:])
STEPS = 20000


class VariedKitchen(SoupPickupKitchen):
    def __init__(self, cases, *, teammate="stay"):
        super().__init__((DISPENSER,), teammate=teammate)
        self.cases = cases

    def reset(self, *, seed=None, options=None):
        case = self.cases[self.episodes % len(self.cases)][:3]
        _, info = super().reset(seed=seed, options=options)
        self.base_env.state.players[0].update_pos_and_or(case[:2], CASES[case])
        self.start = ",".join(map(str, case))
        return self.encode_observation(), info


class Checkpoints(BaseCallback):
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.rows = {}

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self.record()

    def _on_training_end(self):
        self.record()

    def record(self):
        step = self.num_timesteps
        if step % 1000 or step in self.rows:
            return
        groups = {}
        for name, cases in (("original_success", SUCCESS), ("trained_failure", FAILURE), ("held_out", HELD_OUT)):
            rows = []
            for case in cases:
                self.env.cases = (case,)
                result = evaluate(self.model, self.env, recovery=False)
                rows.append(dict(case=case, dish=self.env.first_dish, soup=self.env.first_pickup,
                                 delivery=result["first_delivery"], soups=result["soups"]))
            groups[name] = rows
        if step == 0:
            assert all(r["delivery"] is not None for r in groups["original_success"])
            assert all(r["dish"] is None for g in ("trained_failure", "held_out") for r in groups[g])
        self.rows[step] = groups
        self.model.save(ROOT / f"step_{step}")
        (ROOT / "validation.json").write_text(json.dumps(self.rows, indent=2))
        print(step, {g: [sum(r[k] is not None for r in rows) for k in ("dish", "soup", "delivery")]
                     for g, rows in groups.items()}, flush=True)


def main():
    assert len(set(TRAIN)) == 15 and set(TRAIN).isdisjoint(HELD_OUT)
    assert set(TRAIN) | set(HELD_OUT) == set(CASES)
    ROOT.mkdir(parents=True, exist_ok=False)
    env = Monitor(VariedKitchen(TRAIN), str(ROOT / "train.monitor.csv"),
                  info_keywords=("start", "first_dish", "first_pickup", "learner_sparse_reward"))
    evaluation = VariedKitchen((SUCCESS[0],))
    try:
        model = DQN.load(PARENT, env=env, device="cpu", seed=0, exploration_initial_eps=0.1)
        check = Checkpoints(evaluation)
        initial = model._n_updates
        model.learn(STEPS, callback=check)
        assert sorted(check.rows) == list(range(0, STEPS + 1, 1000))
        assert model._n_updates - initial == 4984
        model.save(ROOT / "final_model")
        config = dict(algorithm="dqn", layout="cramped_room", horizon=400, teammate="stay", seed=0,
                      parent=str(PARENT), train=TRAIN, held_out=HELD_OUT, steps=STEPS, updates=4984)
        (ROOT / "config.json").write_text(json.dumps(config, indent=2))
    finally:
        env.close()
        evaluation.close()


if __name__ == "__main__":
    main()

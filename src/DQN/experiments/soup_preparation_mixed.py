"""Continue preparation training with one- and two-onion starts."""

import json

from overcooked_ai_py.mdp.overcooked_mdp import SoupState
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from src.DQN.experiments.soup_preparation import (
    CASES, CONTINUATION_ROOT, DELIVERY_MODEL, HELD_OUT, IGNITION_MODEL, LIMIT,
    POT, STEPS, TRAIN, ContinuingPreparationKitchen, HandoffChecks, HandoffTrainingDQN, roll_out,
)


ROOT = CONTINUATION_ROOT.with_name("dqn_soup_preparation_mixed_seed0")
PARENT = CONTINUATION_ROOT / "final_model.zip"
ONION_COUNTS = (1, 2)


class MixedPreparationKitchen(ContinuingPreparationKitchen):
    def __init__(self, ignition, delivery):
        super().__init__(ignition, delivery)
        self.cases = tuple((*case, True) for case in TRAIN for _ in ONION_COUNTS)

    def reset(self, *, seed=None, options=None):
        self.initial_onions = ONION_COUNTS[self.episodes % len(ONION_COUNTS)]
        obs, info = super().reset(seed=seed, options=options)
        if self.initial_onions == 1:
            self.base_env.state.objects[POT] = SoupState.get_soup(POT, num_onions=1)
            obs = self.encode_observation()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info["initial_onions"] = self.initial_onions
        info["blue_delivery_score"] = float(info["sparse_r_by_agent"][0])
        return obs, reward, terminated, truncated, info


class MixedChecks(HandoffChecks):
    def record(self):
        step = self.num_timesteps
        if step % 1000 or step in self.rows:
            return
        groups = {}
        for count in ONION_COUNTS:
            rows = []
            for case in CASES:
                result, trace = roll_out(self.ignition, self.delivery, (*case, True),
                                         preparation=self.model, initial_onions=count)
                first_potted = next((row["step"] for row in trace if row["onions_in_pot"] == count + 1), None)
                rows.append(dict(case=case, held_out=case in HELD_OUT, first_potted=first_potted, **result))
            groups[count] = rows
        self.rows[step] = groups
        self.model.save(self.output / f"step_{step}")
        (self.output / "handoff_validation.json").write_text(json.dumps(self.rows, indent=2), encoding="utf-8")
        print(step, {count: {key: sum(row[key] is not None for row in rows)
                             for key in ("first_potted", "third_onion_potted", "delivery")}
                     for count, rows in groups.items()}, flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    ignition = DQN.load(IGNITION_MODEL, device="cpu")
    delivery = DQN.load(DELIVERY_MODEL, device="cpu")
    kitchen = MixedPreparationKitchen(ignition, delivery)
    env = Monitor(kitchen, str(ROOT / "train.monitor.csv"),
                  info_keywords=("start", "initial_onions", "first_onion", "first_full_pot",
                                 "first_fire", "first_pickup", "blue_delivery_score"))
    try:
        model = HandoffTrainingDQN.load(PARENT, env=env, device="cpu", seed=0, exploration_initial_eps=0.3)
        checks = MixedChecks(ignition, delivery, ROOT)
        initial_updates = model._n_updates
        config = dict(algorithm="dqn", layout="cramped_room", horizon=kitchen.horizon,
                      teammate="stay", seed=0, parent=str(PARENT), ignition=str(IGNITION_MODEL),
                      delivery=str(DELIVERY_MODEL), train=TRAIN, held_out=HELD_OUT,
                      starting_onions=ONION_COUNTS, steps=STEPS, exploration_initial_eps=0.3,
                      continue_after_pot=True, preparation_limit=LIMIT, demonstrations=False)
        config_path = ROOT / "config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        model.learn(STEPS, callback=checks)
        assert sorted(checks.rows) == list(range(0, STEPS + 1, 1000))
        config["updates"] = model._n_updates - initial_updates
        assert config["updates"] == 4984
        replay = model.replay_buffer
        full_pot = replay.rewards[:replay.size(), 0] == 4
        assert not replay.dones[:replay.size(), 0][full_pot].any()
        config["full_pot_transitions_in_final_buffer"] = int(full_pot.sum())
        model.save(ROOT / "final_model")
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    finally:
        env.close()


if __name__ == "__main__":
    main()

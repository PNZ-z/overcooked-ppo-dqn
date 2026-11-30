"""Train the third-onion stage and evaluate the full frozen policy handoff."""

import argparse
import json

import numpy as np

from overcooked_ai_py.mdp.overcooked_mdp import SoupState
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.DQN.experiments.solo_curriculum import POT
from src.DQN.experiments.soup_cooking import CookingKitchen
from src.DQN.experiments.soup_handoff import DELIVERY_MODEL, PREPARATION_MODEL, TWO_ONION_OUTPUT, roll_out
from src.DQN.experiments.soup_ignite_west import ROOT as IGNITION_ROOT
from src.DQN.experiments.soup_pickup_varied import CASES, STEPS


ROOT = TWO_ONION_OUTPUT.with_name("dqn_soup_preparation_seed0")
CONTINUATION_ROOT = ROOT.with_name(ROOT.name + "_continuation")
IGNITION_MODEL = IGNITION_ROOT / "final_model.zip"
HELD_OUT = ((1, 1, "S"), (2, 1, "W"), (1, 2, "E"), (2, 2, "W"), (3, 2, "S"))
OLD_SUCCESS = ((1, 1, "N"), (1, 1, "E"), (1, 1, "W"), (2, 1, "N"), (2, 1, "S"), (2, 1, "E"))
TRAIN = tuple(case for case in CASES if case not in HELD_OUT)
LIMIT = 24


class PreparationKitchen(CookingKitchen):
    def __init__(self):
        super().__init__(tuple((*case, True) for case in TRAIN))

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        self.base_env.state.objects[POT] = SoupState.get_soup(POT, num_onions=2)
        self.first_onion = None
        return self.encode_observation(), info

    def step(self, action):
        obs, reward, _, truncated, info = super().step(action)
        state = self.base_env.state
        player = state.players[0]
        if self.first_onion is None and player.has_object() and player.get_object().name == "onion":
            self.first_onion = state.timestep
        terminated = self.first_full_pot is not None or state.timestep == LIMIT
        self.episode_finished = terminated
        info["first_onion"] = self.first_onion
        return obs, reward, terminated, truncated, info


class ContinuingPreparationKitchen(PreparationKitchen):
    def __init__(self, ignition, delivery):
        super().__init__()
        self.ignition_model = ignition
        self.delivery_model = delivery

    def handoff_policy(self):
        if self.first_full_pot is None:
            return None
        return self.ignition_model if self.first_fire is None else self.delivery_model

    def step(self, action):
        # Bypass the short preparation-only termination rule.
        obs, reward, terminated, truncated, info = CookingKitchen.step(self, action)
        state = self.base_env.state
        blue = state.players[0]
        if self.first_onion is None and blue.has_object() and blue.get_object().name == "onion":
            self.first_onion = state.timestep
        timed_out_preparing = self.first_full_pot is None and state.timestep >= LIMIT
        delivered = info["sparse_r_by_agent"][0] > 0
        terminated = terminated or timed_out_preparing or delivered
        self.episode_finished = terminated or truncated
        if info["filled_pot"]:
            assert not terminated and not truncated
        info["first_onion"] = self.first_onion
        return obs, reward, terminated, truncated, info


class HandoffTrainingDQN(DQN):
    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        # One unnormalized kitchen. Store the action actually chosen by the active policy.
        kitchen = self.env.envs[0].unwrapped
        policy = kitchen.handoff_policy()
        if policy is None:
            return super()._sample_action(learning_starts, action_noise, n_envs)
        action, _ = policy.predict(self._last_obs, deterministic=True)
        action = np.asarray(action).reshape(1)
        return action, action


class HandoffChecks(BaseCallback):
    def __init__(self, ignition, delivery, output):
        super().__init__()
        self.ignition = ignition
        self.delivery = delivery
        self.output = output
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
        groups = {"original_success": [], "trained_failure": [], "held_out": []}
        for case in CASES:
            result, _ = roll_out(self.ignition, self.delivery, (*case, True), preparation=self.model)
            group = "held_out" if case in HELD_OUT else "original_success" if case in OLD_SUCCESS else "trained_failure"
            groups[group].append(dict(case=case, **result))
        if step == 0:
            assert all(row["delivery"] is not None for row in groups["original_success"])
            assert all(row["onion_pickup"] is None for g in ("trained_failure", "held_out") for row in groups[g])
        self.rows[step] = groups
        self.model.save(self.output / f"step_{step}")
        (self.output / "handoff_validation.json").write_text(json.dumps(self.rows, indent=2))
        print(step, {g: [sum(r[k] is not None for r in rows)
                         for k in ("onion_pickup", "third_onion_potted", "delivery")]
                     for g, rows in groups.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-after-pot", action="store_true",
                        help="Keep the delivery rollout and return after switching control")
    continuation = parser.parse_args().continue_after_pot
    output = CONTINUATION_ROOT if continuation else ROOT
    output.mkdir(parents=True, exist_ok=False)
    ignition = DQN.load(IGNITION_MODEL, device="cpu")
    delivery = DQN.load(DELIVERY_MODEL, device="cpu")
    kitchen = ContinuingPreparationKitchen(ignition, delivery) if continuation else PreparationKitchen()
    env = Monitor(kitchen, str(output / "train.monitor.csv"),
                  info_keywords=("start", "first_onion", "first_full_pot", "first_fire", "first_pickup"))
    try:
        algorithm = HandoffTrainingDQN if continuation else DQN
        model = algorithm.load(PREPARATION_MODEL, env=env, device="cpu", seed=0, exploration_initial_eps=0.3)
        checks = HandoffChecks(ignition, delivery, output)
        initial = model._n_updates
        model.learn(STEPS, callback=checks)
        assert sorted(checks.rows) == list(range(0, STEPS + 1, 1000))
        assert model._n_updates - initial == 4984
        if continuation:
            replay = model.replay_buffer
            row = replay.rewards[:replay.size(), 0] == 4
            assert row.any() and not replay.dones[:replay.size(), 0][row].any()
        model.save(output / "final_model")
        config = dict(algorithm="dqn", layout="cramped_room", horizon=kitchen.horizon if continuation else LIMIT,
                      teammate="stay", seed=0,
                      parent=str(PREPARATION_MODEL), ignition=str(IGNITION_MODEL),
                      delivery=str(DELIVERY_MODEL), train=TRAIN, held_out=HELD_OUT,
                      steps=STEPS, updates=4984, exploration_initial_eps=0.3,
                      continue_after_pot=continuation, preparation_limit=LIMIT)
        (output / "config.json").write_text(json.dumps(config, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()

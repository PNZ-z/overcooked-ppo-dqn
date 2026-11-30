"""Practice taking soup from two starts using ordinary DQN and the existing rewards."""

import argparse
import json

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, SoupState
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from src.DQN.experiments.dish_recovery import (
    CHECKS, ROOT as RECOVERY_ROOT, RecoveryKitchen, Validation, evaluate,
)
from src.DQN.experiments.solo_curriculum import POT


ROOT = RECOVERY_ROOT.with_name("dqn_soup_pickup_seed0")
DISPENSER_ROOT = ROOT.with_name("dqn_soup_pickup_dispenser_seed0")
PARENT = RECOVERY_ROOT.with_name(RECOVERY_ROOT.name + "_drop_bonus_third_onion_cook") / "mixed/final_model.zip"
STARTS = {"facing_pot": (2, 1), "one_tile_away": (2, 2)}
DISPENSER = "dispenser"


class SoupPickupKitchen(RecoveryKitchen):
    def __init__(self, starts=tuple(STARTS), *, teammate="stay"):
        super().__init__(drop_bonus=0.5, third_onion_bonus=1, cooking_start_bonus=1, teammate=teammate)
        self.starts = starts

    def reset(self, *, seed=None, options=None):
        start = (options or {}).get("start", self.starts[self.episodes % len(self.starts)])
        obs, info = super().reset(seed=seed, options={"recovery": False})
        self.start = start
        self.first_pickup = None
        self.first_dish = None
        if start == "standard":
            return obs, info
        position = (1, 2) if start == DISPENSER else STARTS[start]
        state = self.base_env.state
        blue = state.players[0]
        blue.update_pos_and_or(position, Direction.SOUTH if start == DISPENSER else Direction.NORTH)
        if start != DISPENSER:
            blue.set_object(ObjectState("dish", position))
        state.objects[POT] = SoupState.get_soup(POT, num_onions=3, finished=True)
        return self.encode_observation(), info

    def step(self, action):
        state = self.base_env.state
        blue = state.players[0]
        pot = state.objects.get(POT)
        ready = pot is not None and pot.is_ready
        dispensing = (
            self.first_dish is None and not blue.has_object()
            and action == Action.ACTION_TO_INDEX[Action.INTERACT]
            and self.base_env.mdp.get_terrain_type_at_pos(
                Action.move_in_direction(blue.position, blue.orientation)) == "D"
        )
        obs, reward, done, truncated, info = super().step(action)
        blue = self.base_env.state.players[0]
        if dispensing and blue.has_object() and blue.get_object().name == "dish":
            self.first_dish = self.base_env.state.timestep
        if ready and POT not in self.base_env.state.objects and self.first_pickup is None:
            self.first_pickup = self.base_env.state.timestep
        info.update(start=self.start, first_dish=self.first_dish, first_pickup=self.first_pickup)
        return obs, reward, done, truncated, info


class PickupValidation(Validation):
    def __init__(self, env, directory, starts):
        super().__init__(env, directory)
        self.starts = starts

    def record(self):
        step = self.num_timesteps
        if step not in CHECKS or step in self.rows:
            return
        row = {}
        for start in self.starts:
            # The original evaluator requests a regular reset for each deterministic rollout.
            self.env.starts = (start,)
            result = evaluate(self.model, self.env, recovery=False)
            result["first_pickup"] = self.env.first_pickup
            result["first_dish"] = self.env.first_dish
            row[start] = result
        self.rows[step] = row
        self.model.save(self.directory / f"step_{step}")
        (self.directory / "validation.json").write_text(json.dumps(self.rows, indent=2))
        print(step, {k: (v["first_dish"], v["first_pickup"], v["first_delivery"], v["soups"])
                     for k, v in row.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispenser", action="store_true", help="Continue from the learned pickup policy at the dispenser")
    dispenser = parser.parse_args().dispenser
    starts = (DISPENSER,) if dispenser else tuple(STARTS)
    output = DISPENSER_ROOT if dispenser else ROOT
    parent = ROOT / "final_model.zip" if dispenser else PARENT
    output.mkdir(parents=True, exist_ok=False)
    env = Monitor(SoupPickupKitchen(starts), str(output / "train.monitor.csv"),
                  info_keywords=("start", "first_dish", "first_pickup", "learner_soup_pickup", "learner_sparse_reward"))
    evaluation = SoupPickupKitchen()
    try:
        model = DQN.load(parent, env=env, device="cpu", seed=0, exploration_initial_eps=0.1)
        initial = model._n_updates
        validation_starts = (*starts, *STARTS, "standard") if dispenser else (*STARTS, "standard")
        check = PickupValidation(evaluation, output, validation_starts)
        model.learn(CHECKS[-1], callback=check)
        assert sorted(check.rows) == list(CHECKS) and model._n_updates - initial == 4984
        model.save(output / "final_model")
        config = dict(algorithm="dqn", layout="cramped_room", horizon=400, teammate="stay",
                      seed=0, parent=str(parent), starts=list(starts), training_steps=model.num_timesteps,
                      updates=model._n_updates - initial, drop_bonus=0.5, third_onion_bonus=1,
                      cooking_start_bonus=1)
        (output / "config.json").write_text(json.dumps(config, indent=2))
    finally:
        env.close()
        evaluation.close()


if __name__ == "__main__":
    main()

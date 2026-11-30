"""Isolate the effect of practicing a blocked kitchen start with ordinary DQN."""

import argparse
import json
from pathlib import Path

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.DQN.experiments.solo_curriculum import teacher
from src.DQN.rewards import DQNRewardEnv


ROOT = Path("runs/dqn/curriculum/dqn_dish_recovery_seed0")
PARENT = ROOT.parent / "dqn_action_margin_seed0_trace_extended/margin/updates_250.zip"
CHECKS = (0, 1000, 5000, 10000, 20000)


class RecoveryKitchen(DQNRewardEnv):
    def __init__(self, mixed=False, drop_bonus=0.0, third_onion_bonus=0.0, cooking_start_bonus=0.0,
                 *, teammate="stay"):
        super().__init__(teammate=teammate, shaping_source="learner",
                         cooking_start_bonus=cooking_start_bonus)
        self.mixed = mixed
        self.drop_bonus = drop_bonus
        self.third_onion_bonus = third_onion_bonus
        self.episodes = 0

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        recovery = (options or {}).get("recovery", self.mixed and self.episodes % 2 == 1)
        self.episodes += 1
        if recovery:
            blue = self.base_env.state.players[0]
            blue.update_pos_and_or((1, 1), Direction.WEST)
            blue.set_object(ObjectState("dish", blue.position))
            obs = self.encode_observation()
        info["recovery"] = recovery
        self.recovery = recovery
        self.early_drop = None
        self.first_full_pot = None
        return obs, info

    def step(self, action):
        state = self.base_env.state
        blue = state.players[0]
        target = Action.move_in_direction(blue.position, blue.orientation)
        mdp = self.base_env.mdp
        pot = state.objects.get(target) if mdp.get_terrain_type_at_pos(target) == "P" else None
        filling_pot = (
            action == Action.ACTION_TO_INDEX[Action.INTERACT]
            and blue.has_object() and blue.get_object().name == "onion"
            and pot is not None and pot.is_idle and list(pot.ingredients) == ["onion"] * 2
        )
        candidate = (
            self.early_drop is None and action == Action.ACTION_TO_INDEX[Action.INTERACT]
            and blue.has_object() and blue.get_object().name == "dish"
            and mdp.get_terrain_type_at_pos(target) == "X" and target not in state.objects
            and all(pot not in state.objects for pot in mdp.get_pot_locations())
        )
        obs, reward, done, truncated, info = super().step(action)
        state = self.base_env.state
        if candidate and not state.players[0].has_object() and state.objects[target].name == "dish":
            self.early_drop = state.timestep
            reward += self.drop_bonus
        filled = filling_pot and list(state.objects[target].ingredients) == ["onion"] * 3
        if filled:
            if self.first_full_pot is None:
                self.first_full_pot = state.timestep
            reward += self.third_onion_bonus
        info["filled_pot"] = filled
        info["first_full_pot"] = self.first_full_pot
        info["early_drop"] = self.early_drop
        info["recovery"] = self.recovery
        return obs, reward, done, truncated, info


def verify_route(drop_bonus=0, third_onion_bonus=0, cooking_start_bonus=0):
    env = RecoveryKitchen(drop_bonus=drop_bonus, third_onion_bonus=third_onion_bonus,
                          cooking_start_bonus=cooking_start_bonus)
    try:
        env.reset(seed=10000, options={"recovery": True})
        assert env.step(Action.ACTION_TO_INDEX[Direction.NORTH])[1] == 0
        assert env.step(Action.ACTION_TO_INDEX[Action.INTERACT])[1] == drop_bonus
        assert env.early_drop == 2
        # Picking up and replacing the same plate may not collect a second bonus.
        if drop_bonus:
            for _ in range(2):
                assert env.step(Action.ACTION_TO_INDEX[Action.INTERACT])[1] == 0
        start = env.base_env.state.timestep + 1
        assert not env.base_env.state.players[0].has_object()
        assert env.base_env.state.objects[(1, 0)].name == "dish"
        for step in range(start, 401):
            _, reward, _, _, info = env.step(teacher(env))
            if info["filled_pot"]:
                assert reward == 3 + third_onion_bonus
            if info["learner_cooking_started"]:
                assert reward == cooking_start_bonus
            if info["sparse_r_by_agent"][0] == 20:
                return step
        raise RuntimeError("Scripted feasibility check did not deliver")
    finally:
        env.close()


def evaluate(model, env, recovery):
    obs, _ = env.reset(seed=10000, options={"recovery": recovery})
    first = None
    first_plate_release = None
    first_cooking_start = None
    actions = []
    for step in range(1, 401):
        action = int(model.predict(obs, deterministic=True)[0])
        actions.append(str(Action.INDEX_TO_ACTION[action]))
        obs, _, done, _, info = env.step(action)
        if first_cooking_start is None and info["learner_cooking_started"]:
            first_cooking_start = step
        if recovery and first_plate_release is None:
            blue = env.base_env.state.players[0]
            if not blue.has_object() or blue.get_object().name != "dish":
                first_plate_release = step
        if first is None and info["sparse_r_by_agent"][0] > 0:
            first = step
    assert done and info["teammate_sparse_reward"] == 0
    return dict(first_delivery=first, soups=int(info["learner_sparse_reward"] / 20),
                first_plate_release=first_plate_release, early_drop=info["early_drop"],
                first_full_pot=info["first_full_pot"],
                first_cooking_start=first_cooking_start, cooking_starts=info["learner_cooking_starts"],
                pots=info["learner_potting_onion"], actions=actions)


class Validation(BaseCallback):
    def __init__(self, env, directory):
        super().__init__()
        self.env = env
        self.directory = directory
        self.rows = {}

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self.record()

    def _on_training_end(self):
        self.record()

    def record(self):
        step = self.num_timesteps
        if step not in CHECKS or step in self.rows:
            return
        row = {name: evaluate(self.model, self.env, recovery)
               for name, recovery in (("standard", False), ("recovery", True))}
        self.rows[step] = row
        self.model.save(self.directory / f"step_{step}")
        (self.directory / "validation.json").write_text(json.dumps(self.rows, indent=2))
        print(self.directory.name, step,
              {name: (r["soups"], r["first_delivery"], r["first_plate_release"]) for name, r in row.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drop-bonus", action="store_true", help="Test a one-time 0.5 reward in the mixed-start arm")
    parser.add_argument("--third-onion-bonus", action="store_true", help="Add one point when the third onion is potted")
    parser.add_argument("--cooking-start-bonus", action="store_true", help="Add one point when a full onion pot starts cooking")
    args = parser.parse_args()
    if args.third_onion_bonus and not args.drop_bonus:
        parser.error("--third-onion-bonus requires the --drop-bonus comparison setting")
    if args.cooking_start_bonus and not args.third_onion_bonus:
        parser.error("--cooking-start-bonus requires the --third-onion-bonus comparison setting")
    bonus = 0.5 if args.drop_bonus else 0.0
    third_bonus = 1.0 if args.third_onion_bonus else 0.0
    cooking_bonus = 1.0 if args.cooking_start_bonus else 0.0
    solved = verify_route()
    if bonus:
        verify_route(bonus, third_bonus, cooking_bonus)
    print("Scripted feasibility, first delivery:", solved, flush=True)
    output = ROOT.with_name(ROOT.name + "_drop_bonus") if bonus else ROOT
    if third_bonus:
        output = output.with_name(output.name + "_third_onion")
    if cooking_bonus:
        output = output.with_name(output.name + "_cook")
    output.mkdir(parents=True, exist_ok=False)
    for mixed in ((True,) if bonus else (False, True)):
        directory = output / ("mixed" if mixed else "standard_only")
        directory.mkdir()
        env = Monitor(RecoveryKitchen(mixed, bonus, third_bonus, cooking_bonus), str(directory / "train.monitor.csv"),
                      info_keywords=("recovery", "learner_sparse_reward", "learner_potting_onion",
                                     "early_drop", "first_full_pot", "learner_cooking_starts",
                                     "learner_cooking_start_reward"))
        evaluation = RecoveryKitchen()
        try:
            model = DQN.load(PARENT, env=env, device="cpu", seed=0, exploration_initial_eps=0.1)
            probe = Validation(evaluation, directory)
            initial = model._n_updates
            model.learn(CHECKS[-1], callback=probe)
            assert sorted(probe.rows) == list(CHECKS) and model._n_updates - initial == 4984
            model.save(directory / "final_model")
            config = dict(algorithm="dqn", layout="cramped_room", horizon=400, teammate="stay",
                          seed=0, mixed=mixed, parent=str(PARENT), scripted_first_delivery=solved,
                          training_steps=model.num_timesteps, updates=model._n_updates - initial,
                          drop_bonus=bonus, third_onion_bonus=third_bonus)
            if cooking_bonus:
                config["cooking_start_bonus"] = cooking_bonus
            (directory / "config.json").write_text(json.dumps(config, indent=2))
        finally:
            env.close()
            evaluation.close()


if __name__ == "__main__":
    main()

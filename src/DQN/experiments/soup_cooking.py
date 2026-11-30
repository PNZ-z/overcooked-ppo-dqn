"""Learn to ignite a full pot while retaining the existing soup delivery skill."""

import argparse
import json

from overcooked_ai_py.mdp.overcooked_mdp import SoupState
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.DQN.experiments.dish_recovery import evaluate
from src.DQN.experiments.solo_curriculum import POT
from src.DQN.experiments.soup_pickup_varied import (
    HELD_OUT, ROOT as VARIED_ROOT, STEPS, TRAIN, VariedKitchen,
)


ROOT = VARIED_ROOT.with_name("dqn_soup_cooking_seed0")
BONUS2_ROOT = ROOT.with_name(ROOT.name + "_bonus2")
MORE_UNLIT_ROOT = ROOT.with_name(ROOT.name + "_more_unlit")
MORE_EXPLORATION_ROOT = ROOT.with_name(ROOT.name + "_more_unlit_eps03")
PARENT = VARIED_ROOT / "step_9000.zip"
UNLIT = (2, 1, "N", True)
COOKED_TRAIN = tuple((*case, False) for case in TRAIN)
COOKED_HELD_OUT = tuple((*case, False) for case in HELD_OUT)
STARTS = tuple(start for case in COOKED_TRAIN for start in (UNLIT, case))


class CookingKitchen(VariedKitchen):
    def __init__(self, cases, cooking_bonus=1, *, teammate="stay"):
        super().__init__(cases, teammate=teammate)
        self.cooking_start_bonus = cooking_bonus

    def reset(self, *, seed=None, options=None):
        case = self.cases[self.episodes % len(self.cases)]
        obs, info = super().reset(seed=seed, options=options)
        self.unlit = case[3]
        self.first_fire = None
        if self.unlit:
            self.base_env.state.objects[POT] = SoupState.get_soup(POT, num_onions=3)
            obs = self.encode_observation()
        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        if info["learner_cooking_started"] and self.first_fire is None:
            self.first_fire = self.base_env.state.timestep
        info.update(unlit=self.unlit, first_fire=self.first_fire)
        return obs, reward, done, truncated, info


class CookingValidation(BaseCallback):
    def __init__(self, env, output):
        super().__init__()
        self.env = env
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
        groups = {}
        for name, cases in (("unlit", (UNLIT,)), ("cooked_trained", COOKED_TRAIN),
                            ("cooked_held_out", COOKED_HELD_OUT)):
            rows = []
            for case in cases:
                self.env.cases = (case,)
                result = evaluate(self.model, self.env, recovery=False)
                rows.append(dict(case=case, fire=self.env.first_fire, dish=self.env.first_dish,
                                 soup=self.env.first_pickup, delivery=result["first_delivery"]))
            groups[name] = rows
        self.rows[step] = groups
        self.model.save(self.output / f"step_{step}")
        (self.output / "validation.json").write_text(json.dumps(self.rows, indent=2))
        print(step, groups["unlit"][0], "cooked deliveries",
              sum(r["delivery"] is not None for g in ("cooked_trained", "cooked_held_out")
                  for r in groups[g]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cooking-bonus", type=int, choices=(1, 2), default=1)
    parser.add_argument("--more-unlit", action="store_true",
                        help="Train on three unlit starts per cooked start, with a +1 ignition bonus")
    parser.add_argument("--more-exploration", action="store_true",
                        help="Start epsilon at 0.3 instead of 0.1 for the more-unlit comparison")
    args = parser.parse_args()
    bonus = args.cooking_bonus
    if args.more_unlit and bonus != 1:
        parser.error("--more-unlit requires a +1 cooking bonus")
    if args.more_exploration and not args.more_unlit:
        parser.error("--more-exploration requires --more-unlit")
    output = MORE_UNLIT_ROOT if args.more_unlit else BONUS2_ROOT if bonus == 2 else ROOT
    if args.more_exploration:
        output = MORE_EXPLORATION_ROOT
    initial_epsilon = 0.3 if args.more_exploration else 0.1
    starts = tuple(start for case in COOKED_TRAIN for start in (UNLIT, UNLIT, UNLIT, case)) if args.more_unlit else STARTS
    output.mkdir(parents=True, exist_ok=False)
    env = Monitor(CookingKitchen(starts, cooking_bonus=bonus), str(output / "train.monitor.csv"),
                  info_keywords=("unlit", "start", "first_fire", "first_dish",
                                 "first_pickup", "learner_sparse_reward"))
    evaluation = CookingKitchen((UNLIT,))
    try:
        model = DQN.load(PARENT, env=env, device="cpu", seed=0,
                         exploration_initial_eps=initial_epsilon)
        assert model.exploration_schedule(1.0) == initial_epsilon
        check = CookingValidation(evaluation, output)
        initial = model._n_updates
        model.learn(STEPS, callback=check)
        assert sorted(check.rows) == list(range(0, STEPS + 1, 1000))
        assert model._n_updates - initial == 4984
        model.save(output / "final_model")
        config = dict(algorithm="dqn", layout="cramped_room", horizon=400, teammate="stay",
                      seed=0, parent=str(PARENT), train=starts, held_out=COOKED_HELD_OUT,
                      steps=STEPS, updates=4984, cooking_start_bonus=bonus,
                      exploration_initial_eps=initial_epsilon,
                      exploration_final_eps=model.exploration_final_eps,
                      exploration_fraction=model.exploration_fraction)
        (output / "config.json").write_text(json.dumps(config, indent=2))
    finally:
        env.close()
        evaluation.close()


if __name__ == "__main__":
    main()

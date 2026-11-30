"""Isolate ignition in short episodes before checking the full cooking sequence."""

import argparse
import json

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.DQN.experiments.dish_recovery import evaluate
from src.DQN.experiments.soup_cooking import (
    COOKED_HELD_OUT, COOKED_TRAIN, PARENT, ROOT as COOKING_ROOT, UNLIT, CookingKitchen,
)


ROOT = COOKING_ROOT.with_name("dqn_soup_ignite_seed0")
FRESH_ROOT = ROOT.with_name(ROOT.name + "_fresh")
LIMIT = 8
STEPS = 6000


class IgnitionKitchen(CookingKitchen):
    def __init__(self, case=UNLIT):
        super().__init__((case,))

    def step(self, action):
        obs, reward, _, truncated, info = super().step(action)
        terminated = self.first_fire is not None or self.base_env.state.timestep == LIMIT
        self.episode_finished = terminated
        return obs, reward, terminated, truncated, info


class IgnitionChecks(BaseCallback):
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
        obs, _ = self.env.reset(seed=10000)
        actions = []
        for _ in range(LIMIT):
            action = int(self.model.predict(obs, deterministic=True)[0])
            actions.append(action)
            obs, _, done, _, info = self.env.step(action)
            if done:
                break
        self.rows[step] = dict(first_fire=info["first_fire"], actions=actions)
        self.model.save(self.output / f"step_{step}")
        (self.output / "ignition_validation.json").write_text(json.dumps(self.rows, indent=2))
        print(step, self.rows[step], flush=True)


def full_episode_check(model):
    rows = []
    for case in (UNLIT, *COOKED_TRAIN, *COOKED_HELD_OUT):
        env = CookingKitchen((case,))
        try:
            result = evaluate(model, env, recovery=False)
            rows.append(dict(case=case, fire=env.first_fire, dish=env.first_dish,
                             pickup=env.first_pickup, delivery=result["first_delivery"]))
        finally:
            env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true",
                        help="Train with randomly initialized networks and a fresh optimizer")
    fresh = parser.parse_args().fresh
    output = FRESH_ROOT if fresh else ROOT
    output.mkdir(parents=True, exist_ok=False)
    env = Monitor(IgnitionKitchen(), str(output / "train.monitor.csv"), info_keywords=("first_fire",))
    evaluation = IgnitionKitchen()
    try:
        if fresh:
            model = DQN("MlpPolicy", env, device="cpu", seed=0, learning_rate=0.0005,
                        buffer_size=10000, batch_size=64, learning_starts=64,
                        gamma=0.99, train_freq=4, gradient_steps=1, target_update_interval=1000,
                        exploration_initial_eps=0.3, exploration_final_eps=0.05,
                        exploration_fraction=0.5, policy_kwargs={"net_arch": [128, 128]})
            assert not model.policy.optimizer.state
        else:
            model = DQN.load(PARENT, env=env, device="cpu", seed=0, exploration_initial_eps=0.3)
        initial = model._n_updates
        checks = IgnitionChecks(evaluation, output)
        model.learn(STEPS, callback=checks)
        assert sorted(checks.rows) == list(range(0, STEPS + 1, 1000))
        assert model._n_updates - initial == 1484
        model.save(output / "final_model")
        first = next((step for step, row in checks.rows.items() if row["first_fire"] is not None), STEPS)
        comparison = {}
        for step in sorted({0, first, STEPS}):
            checkpoint = output / f"step_{step}.zip"
            comparison[step] = full_episode_check(DQN.load(checkpoint, device="cpu"))
        (output / "full_validation.json").write_text(json.dumps(comparison, indent=2))
        config = dict(algorithm="dqn", layout="cramped_room", horizon=LIMIT, teammate="stay",
                      seed=0, parent=None if fresh else str(PARENT), training_steps=STEPS, cooking_start_bonus=1,
                      exploration_initial_eps=0.3, horizon_feature=400)
        (output / "config.json").write_text(json.dumps(config, indent=2))
    finally:
        env.close()
        evaluation.close()


if __name__ == "__main__":
    main()

"""Paired Greedy fine-tuning with 0 or 16 Stay transitions per 64-item update."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback

from src.DQN.rewards import DQNRewardEnv
from src.DQN.experiments.solo_curriculum import ROOT as CURRICULUM, SoloKitchen, check


PARENT = CURRICULUM / "solo/final_model.zip"
ROOT = Path("runs/dqn/curriculum/dqn_rehearsal_seed0")


def collect_review(parent):
    # Use the varied empty layouts, but continue the original MDP after each delivery.
    env = SoloKitchen("empty")
    samples = []
    for case in range(20):
        obs, _ = env.reset(seed=3000 + case, options={"case": case})
        trajectory = []
        scored = 0
        for _ in range(400):
            action = int(parent.predict(obs, deterministic=True)[0])
            nxt, reward, done, _, info = DQNRewardEnv.step(env, action)
            trajectory.append((obs, action, nxt, done, reward))
            scored += info["sparse_r_by_agent"][0]
            obs = nxt
        if scored > 0:
            samples.extend(trajectory)
    env.close()
    if not samples:
        raise RuntimeError("No independently successful episodes for rehearsal")
    obs, actions, nxt, done, rewards = map(np.asarray, zip(*samples))
    return (torch.FloatTensor(obs), torch.LongTensor(actions[:, None]), torch.FloatTensor(nxt),
            torch.FloatTensor(done[:, None]), torch.FloatTensor(rewards[:, None]))


class ReviewReplay(ReplayBuffer):
    def sample(self, batch_size, env=None):
        batch = super().sample(batch_size, env)
        assert batch_size == 64
        # Draw a full ordinary batch in both arms to preserve the exploration RNG stream.
        ix = self.review_rng.integers(len(self.review[0]), size=16)
        for dest, source in zip((batch.observations, batch.actions, batch.next_observations,
                                 batch.dones, batch.rewards), self.review):
            dest[-16:] = source[ix]
        self.review_draws += 16
        return batch


class Snapshots(BaseCallback):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps % 1000 == 0:
            self.model.save(self.directory / f"step_{self.num_timesteps}")


def standard_game(model, env, seed):
    obs, _ = env.reset(seed=seed)
    for _ in range(400):
        obs, _, done, _, info = env.step(int(model.predict(obs, deterministic=True)[0]))
    assert done
    events = info["contributions"]
    return dict(seed=seed, blue=events["learner_sparse_reward"], green=events["teammate_sparse_reward"],
                pots=events["learner_potting_onion"], pickups=events["learner_soup_pickup"])


def evaluate(model, directory, partner="greedy"):
    stay = DQNRewardEnv(teammate="stay", shaping_weight=0)
    paired = DQNRewardEnv(teammate=partner, shaping_weight=0)
    history = []
    for step in range(0, 10001, 1000):
        archive = PARENT if step == 0 else directory / f"step_{step}.zip"
        model.set_parameters(archive)
        soups = standard_game(model, stay, 10000)["blue"] / 20
        cases = check(model, "empty")
        success = sum(r["delivered"] for r in cases[1:])
        games = [standard_game(model, paired, seed) for seed in range(10000, 10020)]
        mean = sum(g["blue"] + g["green"] for g in games) / 20
        history.append(dict(step=step, stay_soups=soups, varied=success,
                            retained=soups >= 8 and success >= 16, cases=cases,
                            **{partner: games, f"{partner}_mean": mean}))
        (directory / "evaluation.json").write_text(json.dumps(history, indent=2))
        print(directory.name, step, soups, success, mean, flush=True)
    stay.close()
    paired.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["control", "review25", "random_control"])
    arm = parser.parse_args().arm
    directory = ROOT / arm
    directory.mkdir(parents=True, exist_ok=False)
    partner = "random" if arm == "random_control" else "greedy"
    env = DQNRewardEnv(teammate=partner, shaping_source="learner")
    if arm == "review25":
        review = collect_review(DQN.load(PARENT, device="cpu"))
    model = DQN.load(PARENT, env=env, device="cpu", seed=0, exploration_initial_eps=0.1)
    if arm == "review25":
        buf = ReviewReplay(model.buffer_size, env.observation_space, env.action_space, device="cpu")
        buf.review, buf.review_rng, buf.review_draws = review, np.random.default_rng(71), 0
        model.replay_buffer = buf
    initial = model._n_updates
    model.learn(10000, callback=Snapshots(directory))
    model.save(directory / "step_10000")
    model.save(directory / "final_model")
    updates = model._n_updates - initial
    draws = model.replay_buffer.review_draws if arm == "review25" else 0
    assert updates == 2484 and draws == updates * (16 if arm == "review25" else 0)
    config = dict(algorithm="dqn", layout="cramped_room", horizon=400, seed=0, teammate=partner,
                  updates=updates, kitchen_steps=model.num_timesteps, review_draws=draws,
                  review_pool=len(review[0]) if arm == "review25" else 0,
                  learning_rate=model.learning_rate, batch_size=model.batch_size,
                  parent_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest())
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    env.close()
    evaluate(model, directory, partner)


if __name__ == "__main__":
    main()

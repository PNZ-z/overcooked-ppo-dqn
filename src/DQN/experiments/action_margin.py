"""Compare replay with and without a DQfD-style action margin against Stay."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from src.DQN.experiments.rehearsal import PARENT, ReviewReplay, collect_review, standard_game
from src.DQN.experiments.solo_curriculum import DIRECTIONS, POSITIONS, SoloKitchen
from src.DQN.rewards import DQNRewardEnv


ROOT = Path("runs/dqn/curriculum/dqn_action_margin_seed0")
CHECKS = (0, 4, 9, 25, 100)
MARGIN = 0.8


class MarginDQN(DQN):
    def train(self, gradient_steps, batch_size=64):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size)
            with torch.no_grad():
                future = self.q_net_target(batch.next_observations).amax(dim=1, keepdim=True)
                target = batch.rewards + (1 - batch.dones) * self.gamma * future
            scores = self.q_net(batch.observations)
            actions = batch.actions.long()
            chosen = scores.gather(1, actions)
            td_loss = torch.nn.functional.smooth_l1_loss(chosen, target)
            # ReviewReplay puts the 16 teacher examples at the end of each batch.
            review_scores = scores[-16:]
            offsets = torch.full_like(review_scores, MARGIN).scatter_(1, actions[-16:], 0.0)
            margin_loss = ((review_scores + offsets).amax(dim=1, keepdim=True) - chosen[-16:]).mean()
            optimizer = self.policy.optimizer
            optimizer.zero_grad()
            (td_loss + margin_loss).backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            optimizer.step()
        self._n_updates += gradient_steps


class Probe(BaseCallback):
    def __init__(self, env):
        super().__init__()
        self.env = env
        self.rows = {}

    def _on_step(self):
        return True

    def record(self):
        update = self.model._n_updates - self.start
        if update not in CHECKS or update in self.rows:
            return
        obs, _ = self.env.reset(seed=10000)
        with torch.no_grad():
            q = self.model.q_net(torch.as_tensor(obs[None]))[0].tolist()
        game = standard_game(self.model, self.env, 10000)
        assert game["green"] == 0
        self.rows[update] = dict(game, training_steps=self.model.num_timesteps,
                                 soups=int(game["blue"] / 20), first_action=int(np.argmax(q)), q=q)

    def _on_training_start(self):
        self.start = self.model._n_updates

    def _on_rollout_start(self):
        self.record()

    def _on_training_end(self):
        self.record()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend", action="store_true",
                        help="Reproduce the first 100 updates, then continue to 1,000")
    extended = parser.parse_args().extend
    output = ROOT.with_name(ROOT.name + "_extended") if extended else ROOT
    output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(PARENT.read_bytes()).hexdigest()
    teacher = DQN.load(PARENT, device="cpu")
    review = collect_review(teacher)
    for label, algorithm in (("td", DQN), ("margin", MarginDQN)):
        directory = output / label
        directory.mkdir()
        env = DQNRewardEnv(teammate="stay", shaping_source="learner")
        evaluation = DQNRewardEnv(teammate="stay", shaping_weight=0)
        try:
            model = algorithm.load(PARENT, env=env, device="cpu", seed=0, exploration_initial_eps=0.1)
            buffer = ReviewReplay(model.buffer_size, env.observation_space, env.action_space, device="cpu")
            buffer.review, buffer.review_rng, buffer.review_draws = review, np.random.default_rng(71), 0
            model.replay_buffer = buffer
            probe = Probe(evaluation)
            model.learn(464, callback=probe)
            assert sorted(probe.rows) == list(CHECKS) and buffer.review_draws == 1600
            if extended:
                expected = json.loads((ROOT / label / "evaluation.json").read_text())
                assert json.loads(json.dumps(probe.rows)) == expected
                varied = SoloKitchen("empty")
                try:
                    checks = VariationProbe(varied, probe.start, evaluation)
                    checks.model = model
                    checks.record()
                    model.learn(3600, reset_num_timesteps=False, callback=checks)
                    assert sorted(checks.rows) == [100, 250, 500, 750, 1000]
                    assert buffer.review_draws == 16000
                    (directory / "varied_validation.json").write_text(json.dumps(checks.rows, indent=2))
                finally:
                    varied.close()
            config = dict(algorithm="dqn", layout="cramped_room", horizon=400, teammate="stay", seed=0,
                          parent_sha256=digest, margin=MARGIN if label == "margin" else 0,
                          review_pool=len(review[0]), review_draws=buffer.review_draws,
                          training_steps=model.num_timesteps,
                          learning_rate=model.learning_rate, batch_size=model.batch_size)
            (directory / "config.json").write_text(json.dumps(config, indent=2))
            (directory / "evaluation.json").write_text(json.dumps(probe.rows, indent=2))
            model.save(directory / "final_model")
            print(label, probe.rows, flush=True)
        finally:
            env.close()
            evaluation.close()
    assert hashlib.sha256(PARENT.read_bytes()).hexdigest() == digest


class VariationProbe(BaseCallback):
    def __init__(self, varied, initial_updates, standard):
        super().__init__()
        self.varied = varied
        self.initial_updates = initial_updates
        self.standard = standard
        self.rows = {}

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        self.record()

    def _on_training_end(self):
        self.record()

    def record(self):
        update = self.model._n_updates - self.initial_updates
        if update not in (100, 250, 500, 750, 1000) or update in self.rows:
            return
        games = []
        for case in range(len(POSITIONS) * len(DIRECTIONS)):
            obs, _ = self.varied.reset(seed=10000 + case, options={"case": case})
            for _ in range(400):
                action = int(self.model.predict(obs, deterministic=True)[0])
                obs, _, done, _, info = DQNRewardEnv.step(self.varied, action)
            assert done and not info["teammate_sparse_reward"]
            games.append(dict(position=POSITIONS[case // 4], facing=DIRECTIONS[case % 4],
                              soups=int(info["learner_sparse_reward"] / 20)))
        standard = standard_game(self.model, self.standard, 10000)
        soups = [row["soups"] for row in games]
        self.rows[update] = dict(standard_soups=int(standard["blue"] / 20), games=games)
        print(update, "standard", int(standard["blue"] / 20), "at least nine",
              sum(n >= 9 for n in soups), "range", (min(soups), max(soups)), flush=True)


if __name__ == "__main__":
    main()

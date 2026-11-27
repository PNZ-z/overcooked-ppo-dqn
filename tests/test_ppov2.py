"""Integration checks for the entropy schedule and contribution diagnostics."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from src.ppov2.evaluate import assess
from src.ppov2.train import MetricsEnv, TrainingDiagnostics, linear_coefficient


class RecordingPPO(PPO):
    def train(self):
        self.used_entropy_coefficients.append(self.ent_coef)
        super().train()


class PPOv2Tests(unittest.TestCase):
    def test_entropy_boundaries(self):
        self.assertEqual(linear_coefficient(0, 0.2, 0.1, 300_000), 0.2)
        self.assertAlmostEqual(linear_coefficient(100_000, 0.2, 0.1, 300_000), 1 / 6)
        self.assertEqual(linear_coefficient(300_000, 0.2, 0.1, 300_000), 0.1)
        self.assertEqual(linear_coefficient(400_000, 0.2, 0.1, 300_000), 0.1)

    def test_schedule_reaches_optimizer_and_terminal_metrics_survive_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            env = MetricsEnv(horizon=4, teammate="stay")
            callback = TrainingDiagnostics(directory, entropy_horizon=16, shaping_horizon=16)
            try:
                model = RecordingPPO("MlpPolicy", Monitor(env), seed=0, device="cpu",
                                     n_steps=8, batch_size=8, n_epochs=1, ent_coef=0.2)
                model.used_entropy_coefficients = []
                model.learn(16, callback=callback)
                np.testing.assert_allclose(model.used_entropy_coefficients, [0.15, 0.1])
                self.assertEqual(env.shaping_weight, 0.0)
                with (Path(directory) / "training_episodes.csv").open() as stream:
                    episodes = list(csv.DictReader(stream))
                with (Path(directory) / "training_rollouts.csv").open() as stream:
                    rollouts = list(csv.DictReader(stream))
                self.assertEqual(len(episodes), 4)
                self.assertEqual(len(rollouts), 2)
                self.assertTrue(all(int(row["episode_length"]) == 4 for row in episodes))
                self.assertEqual(sum(int(row[f"action_{i}_count"])
                                     for row in rollouts for i in range(6)), 16)
                self.assertTrue(all(np.isfinite(float(row["sampled_entropy_estimate"]))
                                    for row in rollouts))
                self.assertIn("learner_potting_onion", episodes[0])
            finally:
                callback.close()
                env.close()

    def test_acceptance_requires_score_and_contribution(self):
        self.assertTrue(assess(180, 200, 16)["passed"])
        self.assertFalse(assess(180, 200, 15)["passed"])
        self.assertFalse(assess(180, 180, 20)["passed"])


if __name__ == "__main__":
    unittest.main()

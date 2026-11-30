import tempfile
import unittest
from pathlib import Path

import numpy as np
from overcooked_ai_py.mdp.actions import Action
from stable_baselines3 import PPO

from src.ppov3.self_play import SelfPlayEnv
from src.ppov3.train import FineTuneEnv, PhaseMetrics


class SelfPlayTests(unittest.TestCase):
    def test_joint_step_observations_and_reset(self):
        env = SelfPlayEnv(horizon=2)
        try:
            observations = env.reset()
            np.testing.assert_array_equal(observations[0], env.game.encode_observation())
            np.testing.assert_array_equal(observations[:, -1], [1.0, 1.0])
            stay = Action.ACTION_TO_INDEX[Action.STAY]
            obs, rewards, dones, _ = env.step(np.array([stay, stay]))
            self.assertEqual(env.game.base_env.state.timestep, 1)
            np.testing.assert_array_equal(obs[:, -1], [0.5, 0.5])
            np.testing.assert_array_equal(rewards, [0.0, 0.0])
            self.assertFalse(dones.any())
            obs, _, dones, infos = env.step(np.array([stay, stay]))
            self.assertTrue(dones.all())
            self.assertEqual(infos[0]["episode"]["l"], 2)
            self.assertNotIn("episode", infos[1])
            self.assertEqual([item["terminal_observation"][-1] for item in infos], [0.0, 0.0])
            np.testing.assert_array_equal(obs, observations)
        finally:
            env.close()

    def test_transfer_keeps_weights_and_accounts_for_both_players(self):
        shared = SelfPlayEnv(horizon=4)
        greedy = FineTuneEnv(horizon=4, teammate="greedy")
        try:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                model = PPO("MlpPolicy", shared, n_steps=4, batch_size=4, n_epochs=1, device="cpu")
                before = PhaseMetrics(output, offset=0)
                model.learn(8, callback=before)
                self.assertEqual(len(before.episodes), 1)
                self.assertEqual(before.rollouts[0]["environment_steps"], 4)
                self.assertEqual(before.rollouts[0]["phase_agent_transitions"], 8)
                self.assertEqual([sum(n) for n in before.actions], [4, 4])
                model.save(output / "shared")
                transferred = PPO.load(output / "shared.zip", env=greedy, device="cpu")
                self.assertEqual(transferred.n_envs, 1)
                for p, q in zip(model.policy.parameters(), transferred.policy.parameters()):
                    self.assertTrue(p.equal(q))
                after_dir = output / "after"
                after_dir.mkdir()
                after = PhaseMetrics(after_dir, offset=4)
                transferred.learn(4, callback=after)
                self.assertEqual(len(after.episodes), 1)
                self.assertEqual(after.rollouts[0]["environment_steps"], 8)
                self.assertEqual(after.rollouts[0]["phase_agent_transitions"], 4)
        finally:
            shared.close()
            greedy.close()

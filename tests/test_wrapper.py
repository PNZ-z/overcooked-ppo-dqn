"""Run with uv run python -m unittest discover -s tests -p 'test_*.py'."""

import unittest

import numpy as np
from overcooked_ai_py.mdp.actions import Action
from stable_baselines3.common.env_checker import check_env

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv


class WrapperTests(unittest.TestCase):
    def test_sb3_interface(self):
        env = SingleAgentOvercookedEnv(horizon=4)
        try:
            check_env(env, warn=True)
        finally:
            env.close()

    def test_horizon_rewards_and_invalid_actions(self):
        env = SingleAgentOvercookedEnv(horizon=12, shaping_weight=0.5)
        try:
            with self.assertRaises(RuntimeError):
                env.step(0)
            obs, _ = env.reset(seed=3)
            self.assertEqual(obs.dtype, np.float32)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(obs[-1], 1.0)
            with self.assertRaises(ValueError):
                env.step(env.action_space.n)
            for step in range(12):
                obs, reward, terminated, truncated, info = env.step(step % 6)
                self.assertEqual(env.base_env.state.timestep, step + 1)
                self.assertAlmostEqual(
                    reward, info["sparse_reward"] + 0.5 * info["team_shaped_reward"]
                )
                self.assertEqual(terminated, step == 11)
                self.assertFalse(truncated)
            self.assertEqual(obs[-1], 0.0)
            with self.assertRaises(RuntimeError):
                env.step(0)
            env.reset()
            self.assertEqual(env.base_env.state.timestep, 0)
        finally:
            env.close()

    def test_seeded_teammates_and_rng_isolation(self):
        for teammate in ("greedy", "stay", "random"):
            with self.subTest(teammate=teammate):
                env = SingleAgentOvercookedEnv(horizon=20, teammate=teammate)
                try:
                    traces = []
                    for _ in range(2):
                        obs, _ = env.reset(seed=42)
                        trace = [obs.copy()]
                        for step in range(20):
                            # External draws must not affect the teammate.
                            np.random.random(7)
                            before = np.random.get_state()
                            obs, _, _, _, _ = env.step(step % 6)
                            after = np.random.get_state()
                            np.testing.assert_array_equal(before[1], after[1])
                            self.assertEqual(before[2:], after[2:])
                            trace.append(obs.copy())
                        traces.append(trace)
                    np.testing.assert_array_equal(traces[0], traces[1])
                finally:
                    env.close()

    def test_stay_teammate_and_shaping_schedule(self):
        from stable_baselines3.common.monitor import Monitor
        from stable_baselines3.common.vec_env import DummyVecEnv

        from src.train_ppo import ShapingSchedule

        env = SingleAgentOvercookedEnv(horizon=4, teammate="stay")
        vec = DummyVecEnv([lambda: Monitor(env)])
        try:
            obs, _ = env.reset(seed=0)
            teammate_start = env.base_env.state.players[1].pos_and_or
            stay = Action.ACTION_TO_INDEX[Action.STAY]
            env.step(stay)
            self.assertEqual(env.base_env.state.players[1].pos_and_or, teammate_start)
            # Exercise the real callback through a short learn(), verifying that
            # the schedule reaches the underlying env through Monitor.
            from stable_baselines3 import PPO

            model = PPO("MlpPolicy", vec, n_steps=4, batch_size=4, n_epochs=1,
                        seed=0, device="cpu")
            model.learn(4, callback=ShapingSchedule(1.0, 4))
            self.assertEqual(env.shaping_weight, 0.0)
        finally:
            vec.close()


if __name__ == "__main__":
    unittest.main()

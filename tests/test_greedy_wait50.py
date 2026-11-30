import unittest

import numpy as np
from overcooked_ai_py.mdp.actions import Action

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv


class GreedyWaitTest(unittest.TestCase):
    def test_pauses_reproduce_without_changing_global_rng(self):
        env = SingleAgentOvercookedEnv(teammate="greedy_wait50")
        self.addCleanup(env.close)
        traces = []
        for _ in range(2):
            env.reset(seed=10000)
            self.assertEqual(env.teammate.forced_waits, 0)
            trajectory = []
            for step in range(400):
                before = np.random.get_state()
                previous = env.base_env.state.players[1].pos_and_or
                waits = env.teammate.forced_waits
                obs, reward, done, truncated, _ = env.step(Action.ACTION_TO_INDEX[Action.STAY])
                after = np.random.get_state()
                self.assertEqual(before[0], after[0])
                np.testing.assert_array_equal(before[1], after[1])
                self.assertEqual(before[2:], after[2:])
                if env.teammate.forced_waits > waits:
                    self.assertEqual(env.base_env.state.players[1].pos_and_or, previous)
                trajectory.append((obs.tolist(), reward, done, truncated, env.teammate.forced_waits))
            self.assertTrue(done)
            self.assertFalse(truncated)
            self.assertTrue(150 < env.teammate.forced_waits < 250)
            traces.append(trajectory)
        self.assertEqual(traces[0], traces[1])

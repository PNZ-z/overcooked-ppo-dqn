import unittest

import numpy as np

from src.DQN.experiments.solo_curriculum import SoloKitchen, STAGES, teacher
from src.DQN.rewards import DQNRewardEnv


class SoloCurriculumTest(unittest.TestCase):
    def test_empty_standard_matches_unmodified_kitchen(self):
        env = SoloKitchen("empty")
        baseline = DQNRewardEnv(teammate="stay", shaping_source="learner")
        self.addCleanup(env.close)
        self.addCleanup(baseline.close)
        actual, _ = env.reset(seed=10000, options={"case": -1})
        expected, _ = baseline.reset(seed=10000)
        np.testing.assert_array_equal(actual, expected)
        self.assertFalse(env.base_env.state.objects)
        self.assertTrue(all(not p.has_object() for p in env.base_env.state.players))

    def test_every_stage_allows_personal_delivery(self):
        for stage in STAGES:
            env = SoloKitchen(stage)
            self.addCleanup(env.close)
            env.reset(seed=10000, options={"case": -1})
            green = env.base_env.state.players[1].pos_and_or
            for _ in range(100):
                _, _, done, _, info = env.step(teacher(env))
                self.assertEqual(env.base_env.state.players[1].pos_and_or, green)
                if done:
                    break
            self.assertTrue(done)
            self.assertEqual(list(info["sparse_r_by_agent"]), [20, 0])

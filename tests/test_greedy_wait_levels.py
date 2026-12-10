import unittest

from overcooked_ai_py.mdp.actions import Action

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.env.teammates import GREEDY_WAIT_PROBABILITIES, GreedyWait, GreedyWait50


STAY = Action.ACTION_TO_INDEX[Action.STAY]


def pause_trace(teammate, seed):
    env = SingleAgentOvercookedEnv(teammate=teammate, shaping_weight=0.0)
    try:
        env.reset(seed=seed)
        positions = []
        done = False
        while not done:
            _, _, done, _, _ = env.step(STAY)
            positions.append(env.base_env.state.players[1].pos_and_or)
        return env.teammate.forced_waits, positions
    finally:
        env.close()


class GreedyWaitLevelsTest(unittest.TestCase):
    def test_pause_rate_follows_probability(self):
        bounds = {"greedy_wait25": (60, 140), "greedy_wait50": (150, 250), "greedy_wait75": (260, 340)}
        for teammate, (low, high) in bounds.items():
            with self.subTest(teammate=teammate):
                waits, _ = pause_trace(teammate, 20000)
                self.assertTrue(low < waits < high, waits)

    def test_levels_reproduce_per_seed(self):
        for teammate in GREEDY_WAIT_PROBABILITIES:
            with self.subTest(teammate=teammate):
                self.assertEqual(pause_trace(teammate, 20001), pause_trace(teammate, 20001))

    def test_original_class_is_half_probability(self):
        env = SingleAgentOvercookedEnv(teammate="greedy_wait50")
        self.addCleanup(env.close)
        self.assertIsInstance(env.teammate, GreedyWait)
        self.assertEqual(env.teammate.wait_probability, 0.5)
        self.assertEqual(GreedyWait50(env.base_env.mlam).wait_probability, 0.5)

    def test_rejects_invalid_probability(self):
        env = SingleAgentOvercookedEnv(teammate="greedy")
        self.addCleanup(env.close)
        for probability in (-0.1, 1.0):
            with self.assertRaises(ValueError):
                GreedyWait(env.base_env.mlam, probability)
        with self.assertRaises(ValueError):
            SingleAgentOvercookedEnv(teammate="greedy_wait10")


if __name__ == "__main__":
    unittest.main()

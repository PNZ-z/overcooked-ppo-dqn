import unittest

from src.final_eval import AGENTS, SEEN, TEAMMATES, TEST_SEEDS, run_job


class FinalEvalTest(unittest.TestCase):
    def test_stay_keeps_one_checked_game(self):
        name, teammate, games = run_job(("ceiling", "reference", None, "stay", [20000, 20001]))
        self.assertEqual((name, teammate), ("ceiling", "stay"))
        self.assertEqual(len(games), 1)
        seed, row = games[0]
        self.assertEqual(seed, 20000)
        # The teacher cooks alone: nine soups in 400 steps, all its own.
        self.assertEqual((row["team_score"], row["learner_score"]), (180, 180))

    def test_floor_leaves_greedy_blocked(self):
        _, _, games = run_job(("floor", "reference", None, "greedy", [20000, 20001]))
        self.assertEqual(len(games), 2)
        for _, row in games:
            self.assertEqual(row["learner_interact_actions"], 0)
            self.assertEqual(row["learner_score"], 0)

    def test_protocol_constants(self):
        self.assertEqual((TEST_SEEDS.start, TEST_SEEDS.stop), (20000, 20500))
        self.assertEqual(set(TEAMMATES), {"greedy", "stay", "random",
                                          "greedy_wait25", "greedy_wait50", "greedy_wait75"})
        # Slow Greedy is unseen by both algorithms; Greedy is unseen only by PPO.
        for algorithm in ("ppo", "dqn"):
            self.assertFalse(any(name.startswith("greedy_wait") for name in SEEN[algorithm]))
        self.assertNotIn("greedy", SEEN["ppo"])
        self.assertIn("greedy", SEEN["dqn"])
        self.assertEqual(sorted(seed for _algorithm, seed, _path in AGENTS.values()), [0, 1, 2, 13, 37, 101, 101])


if __name__ == "__main__":
    unittest.main()

import unittest

from src.final_eval import CeilingAgent
from src.notebook_replay import UntrainedDQN, UntrainedPPO, play, player


class NotebookReplayTest(unittest.TestCase):
    def test_game_keeps_every_state_and_scores(self):
        game = play(CeilingAgent(), "teacher", "stay", 20000, tile_size=20)
        self.assertEqual(len(game.frames), 401)
        self.assertEqual(len(game.learner_scores), 401)
        self.assertEqual(game.team_score, 180)  # Same as the ceiling in the final test.

    def test_untrained_agents_play_a_full_game(self):
        for agent in (UntrainedPPO(seed=0), UntrainedDQN(seed=101)):
            with self.subTest(agent=type(agent).__name__):
                game = play(agent, "untrained", "stay", 20000, tile_size=20)
                self.assertEqual(len(game.frames), 401)
                self.assertEqual(game.team_score, 0)

    def test_player_embeds_first_frame_and_rejects_mismatched_games(self):
        game = play(UntrainedDQN(seed=101), "untrained", "stay", 20000, tile_size=20)
        html = player([game, game], "title")
        self.assertIn('src="data:image/png;base64,', html)
        self.assertIn("step", html)
        short = play(UntrainedDQN(seed=101), "untrained", "stay", 20000, tile_size=20)
        short.frames = short.frames[:10]
        with self.assertRaises(ValueError):
            player([game, short])


if __name__ == "__main__":
    unittest.main()

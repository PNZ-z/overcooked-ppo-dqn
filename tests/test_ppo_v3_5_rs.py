import unittest

from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import SoupState

from src.ppov3.reward_shaping import ServingYieldEnv


class ServingYieldTests(unittest.TestCase):
    def make_env(self, penalty, *, learner_has_soup=False):
        env = ServingYieldEnv(penalty=penalty, teammate="stay", shaping_weight=0.0)
        self.addCleanup(env.close)
        mdp = env.base_env.mdp

        def start():
            state = mdp.get_standard_start_state()
            learner, teammate = state.players
            learner.update_pos_and_or(env.serving_tile, Direction.SOUTH)
            teammate.set_object(SoupState.get_soup(teammate.position, num_onions=3, finished=True))
            if learner_has_soup:
                learner.set_object(SoupState.get_soup(learner.position, num_onions=3, finished=True))
            return state

        env.base_env.start_state_fn = start
        env.reset(seed=0)
        return env

    def test_wait_threshold_yield_and_reset(self):
        for penalty in (0.05, 0.0):
            with self.subTest(penalty=penalty):
                env = self.make_env(penalty)
                self.assertEqual(env.serving_tile, (3, 2))
                stay = Action.ACTION_TO_INDEX[Action.STAY]
                for expected in (0.0, 0.0, -penalty, -penalty):
                    _, reward, _, _, info = env.step(stay)
                    self.assertEqual(reward, expected)
                    self.assertTrue(info["serving_blocked"])
                    self.assertEqual(info["sparse_reward"], 0.0)
                _, reward, _, _, info = env.step(Action.ACTION_TO_INDEX[Direction.WEST])
                self.assertEqual(reward, 0.0)
                self.assertFalse(info["serving_blocked"])
                self.assertEqual(env.block_streak, 0)
                self.assertEqual(env.blocked_steps, 4)
                env.reset(seed=0)
                self.assertEqual(env.blocked_steps, 0)
                self.assertEqual(env.penalty_total, 0.0)
                self.assertEqual(env.step(stay)[1], 0.0)

    def test_can_deliver_when_both_players_hold_soup(self):
        env = self.make_env(0.05, learner_has_soup=True)
        stay = Action.ACTION_TO_INDEX[Action.STAY]
        for _ in range(4):
            _, reward, _, _, info = env.step(stay)
            self.assertEqual(reward, 0.0)
            self.assertFalse(info["serving_blocked"])
        _, reward, _, _, info = env.step(Action.ACTION_TO_INDEX[Action.INTERACT])
        self.assertEqual(reward, 20.0)
        self.assertEqual(info["sparse_reward"], 20.0)

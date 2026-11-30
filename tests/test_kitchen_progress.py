import unittest

import numpy as np
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, SoupState

from src.DQN.rewards import KitchenProgressEnv


class KitchenProgressTest(unittest.TestCase):
    def setUp(self):
        self.env = KitchenProgressEnv(teammate="stay")
        self.addCleanup(self.env.close)
        self.env.reset(seed=0)
        self.state = self.env.base_env.state
        self.pot = (2, 0)

    def test_stages_and_correct_recipe(self):
        for count in (1, 2, 3):
            self.state.objects[self.pot] = SoupState.get_soup(self.pot, num_onions=count)
            self.assertEqual(self.env.kitchen_potential(), count)
        for options, expected in [
            (dict(num_onions=3, cooking_tick=1), 4),
            (dict(num_onions=3, finished=True), 5),
            (dict(num_onions=2, num_tomatoes=1, finished=True), 0),
            (dict(num_onions=1, finished=True), 0),
        ]:
            self.state.objects[self.pot] = SoupState.get_soup(self.pot, **options)
            self.assertEqual(self.env.kitchen_potential(), expected)

    def test_real_transitions(self):
        player = self.state.players[0]
        player.update_pos_and_or((2, 1), Direction.NORTH)
        player.set_object(ObjectState("onion", player.position))
        interact = Action.ACTION_TO_INDEX[Action.INTERACT]
        self.assertAlmostEqual(self.env.step(interact)[1], 0.99)
        state = self.env.base_env.state
        state.objects[self.pot] = SoupState.get_soup(self.pot, num_onions=3, finished=True)
        state.players[0].set_object(ObjectState("dish", (2, 1)))
        self.assertAlmostEqual(self.env.step(interact)[1], 0.99 * 7 - 5)
        self.env.base_env.state.players[0].update_pos_and_or((1, 2), Direction.WEST)
        for _ in range(2):  # Put onto counter, then pick back up.
            self.assertAlmostEqual(self.env.step(interact)[1], -0.07)
        self.env.base_env.state.players[0].update_pos_and_or((3, 2), Direction.SOUTH)
        _, reward, _, _, info = self.env.step(interact)
        self.assertEqual((reward, info["sparse_reward"]), (13, 20))

    def test_team_progress_sums_shared_and_held_objects_once(self):
        self.state.objects[self.pot] = SoupState.get_soup(self.pot, num_onions=2)
        teammate = self.state.players[1]
        teammate.set_object(SoupState.get_soup(teammate.position, num_onions=3, finished=True))
        self.assertEqual(self.env.kitchen_potential(), 9)

    def test_terminal_and_random_reproducibility(self):
        env = KitchenProgressEnv(horizon=1, teammate="stay")
        self.addCleanup(env.close)
        env.reset(seed=2)
        env.base_env.state.objects[self.pot] = SoupState.get_soup(self.pot, num_onions=2)
        _, reward, done, _, info = env.step(Action.ACTION_TO_INDEX[Action.STAY])
        self.assertTrue(done)
        self.assertEqual((reward, info["progress_total"], info["team_sparse_total"]), (-2, -2, 0))
        random_env = KitchenProgressEnv(teammate="random")
        self.addCleanup(random_env.close)

        def trajectory(seed):
            random_env.reset(seed=seed)
            return np.stack([random_env.step(i % 6)[0] for i in range(100)])

        np.testing.assert_array_equal(trajectory(11), trajectory(11))
        self.assertFalse(np.array_equal(trajectory(11), trajectory(12)))

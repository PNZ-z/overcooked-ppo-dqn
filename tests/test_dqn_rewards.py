import unittest

import numpy as np
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import SoupState

from src.DQN.rewards import DQNRewardEnv


class DQNRewardTest(unittest.TestCase):
    def test_delivery_credit_preserves_team_score(self):
        for personal in (False, True):
            env = DQNRewardEnv(shaping_source="learner", learner_only_delivery=personal)
            self.addCleanup(env.close)
            for delivering_player in (0, 1):
                with self.subTest(personal=personal, player=delivering_player):
                    env.reset(seed=0)
                    player = env.base_env.state.players[delivering_player]
                    player.update_pos_and_or((3, 2), Direction.SOUTH)
                    player.set_object(SoupState.get_soup(player.position, num_onions=3, finished=True))
                    teammate_action = Action.INTERACT if delivering_player == 1 else Action.STAY
                    env.teammate.action = lambda state: (teammate_action, {})
                    action = Action.INTERACT if delivering_player == 0 else Action.STAY
                    _, reward, _, _, info = env.step(Action.ACTION_TO_INDEX[action])
                    self.assertEqual(info["sparse_reward"], 20)
                    self.assertEqual(reward, 0 if personal and delivering_player == 1 else 20)

    def test_cooking_reward_requires_correct_recipe_and_only_pays_once(self):
        env = DQNRewardEnv(teammate="stay", shaping_source="learner",
                           shaping_weight=0.5, cooking_start_bonus=1)
        self.addCleanup(env.close)
        for onions in (1, 3):
            env.reset(seed=0)
            env.base_env.state.players[0].update_pos_and_or((2, 1), Direction.NORTH)
            env.base_env.state.objects[(2, 0)] = SoupState.get_soup((2, 0), num_onions=onions)
            _, reward, _, _, info = env.step(Action.ACTION_TO_INDEX[Action.INTERACT])
            self.assertTrue(env.base_env.state.objects[(2, 0)].is_cooking)
            self.assertEqual(reward, 0.5 if onions == 3 else 0)
            self.assertEqual(info["learner_cooking_started"], onions == 3)
            _, reward, _, _, _ = env.step(Action.ACTION_TO_INDEX[Action.INTERACT])
            self.assertEqual(reward, 0)
            self.assertEqual(env.cooking_starts, int(onions == 3))

    def test_teammate_cooking_does_not_pay_learner_bonus(self):
        env = DQNRewardEnv(cooking_start_bonus=1, shaping_source="learner")
        self.addCleanup(env.close)
        env.reset(seed=0)
        env.base_env.state.players[1].update_pos_and_or((2, 1), Direction.NORTH)
        env.base_env.state.objects[(2, 0)] = SoupState.get_soup((2, 0), num_onions=3)
        env.teammate.action = lambda state: (Action.INTERACT, {})
        _, reward, _, _, info = env.step(Action.ACTION_TO_INDEX[Action.STAY])
        self.assertTrue(env.base_env.state.objects[(2, 0)].is_cooking)
        self.assertEqual(reward, 0)
        self.assertFalse(info["learner_cooking_started"])

    def test_wall_penalty_excludes_turns_interactions_and_players(self):
        env = DQNRewardEnv(horizon=5, teammate="stay", shaping_weight=0, wall_penalty=0.01)
        self.addCleanup(env.close)
        env.reset(seed=0)
        player = env.base_env.state.players[0]
        player.update_pos_and_or((1, 2), Direction.NORTH)
        south = Action.ACTION_TO_INDEX[Direction.SOUTH]
        _, reward, _, _, _ = env.step(south)
        self.assertEqual(reward, 0)
        _, reward, _, _, info = env.step(south)
        self.assertEqual(reward, -0.01)
        self.assertTrue(info["learner_wall_hit"])
        _, reward, _, _, _ = env.step(Action.ACTION_TO_INDEX[Action.INTERACT])
        self.assertEqual(reward, 0)
        env.base_env.state.players[0].update_pos_and_or((2, 1), Direction.EAST)
        _, reward, _, _, _ = env.step(Action.ACTION_TO_INDEX[Direction.EAST])
        self.assertEqual(reward, 0)
        _, _, done, _, info = env.step(Action.ACTION_TO_INDEX[Action.STAY])
        self.assertTrue(done)
        self.assertEqual(info["learner_wall_hits"], 1)
        self.assertEqual(info["learner_wall_penalty"], 0.01)
        env.reset(seed=0)
        self.assertEqual(env.wall_hits, 0)

    def test_wall_penalty_preserves_transitions(self):
        original = DQNRewardEnv(horizon=80, shaping_source="learner", teammate="greedy_wait50")
        penalized = DQNRewardEnv(horizon=80, shaping_source="learner",
                                teammate="greedy_wait50", wall_penalty=0.01)
        for env in (original, penalized):
            self.addCleanup(env.close)
            env.reset(seed=123)
        hits = 0
        for action in np.random.default_rng(123).integers(0, 6, 80):
            obs_a, reward_a, done_a, trunc_a, info_a = original.step(int(action))
            obs_b, reward_b, done_b, trunc_b, info_b = penalized.step(int(action))
            np.testing.assert_array_equal(obs_a, obs_b)
            self.assertEqual((done_a, trunc_a), (done_b, trunc_b))
            self.assertEqual(info_a["sparse_reward"], info_b["sparse_reward"])
            self.assertAlmostEqual(reward_a - reward_b, info_b["learner_step_wall_penalty"])
            hits += int(info_b["learner_wall_hit"])
        self.assertGreater(hits, 0)
        self.assertEqual(info_b["learner_wall_hits"], hits)

    def test_only_teammate_shaping_is_removed(self):
        team, learner = [DQNRewardEnv(horizon=80, shaping_weight=0.5, shaping_source=mode)
                         for mode in ("team", "learner")]
        for env in (team, learner):
            self.addCleanup(env.close)
            env.reset(seed=123)
        teammate_shaping = 0.0
        learner_shaping = 0.0
        for action in np.random.default_rng(123).integers(0, 6, size=80):
            obs_a, reward_a, *end_a, info_a = team.step(int(action))
            obs_b, reward_b, *end_b, info_b = learner.step(int(action))
            np.testing.assert_array_equal(obs_a, obs_b)
            np.testing.assert_array_equal(info_a["shaped_r_by_agent"], info_b["shaped_r_by_agent"])
            self.assertEqual(end_a, end_b)
            self.assertEqual(info_a["sparse_reward"], info_b["sparse_reward"])
            own, partner = info_a["shaped_r_by_agent"]
            self.assertAlmostEqual(reward_b, info_b["sparse_reward"] + 0.5 * own)
            self.assertAlmostEqual(reward_a - reward_b, 0.5 * partner)
            teammate_shaping += partner
            learner_shaping += own
        self.assertGreater(teammate_shaping, 0)
        self.assertEqual(info_b["learner_shaped_reward"], learner_shaping)
        self.assertEqual(info_a["learner_weighted_shaping"], 0.5 * learner_shaping)

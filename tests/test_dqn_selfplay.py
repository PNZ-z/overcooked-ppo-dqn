import unittest

import numpy as np
from stable_baselines3 import DQN

from overcooked_ai_py.mdp.actions import Direction, Action
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState
from src.DQN.rewards import DQNRewardEnv, KitchenProgressEnv
from src.DQN.selfplay import SharedReplayBuffer


class SelfPlayReplayTest(unittest.TestCase):
    def test_only_player_who_pots_gets_shaping_in_replay(self):
        env = DQNRewardEnv(teammate="selfplay", shaping_source="learner", shaping_weight=0.5)
        self.addCleanup(env.close)
        buf = SharedReplayBuffer(8, env.observation_space, env.action_space, device="cpu")
        env.record_partner_transition = True
        for actor in (0, 1):
            env.reset(seed=0)
            player = env.base_env.state.players[actor]
            player.update_pos_and_or((2, 1), Direction.NORTH)
            player.set_object(ObjectState("onion", player.position))
            actions = [Action.ACTION_TO_INDEX[Action.STAY]] * 2
            actions[actor] = Action.ACTION_TO_INDEX[Action.INTERACT]
            env.partner_predict = lambda obs: actions[1]
            obs = env.encode_observation()
            nxt, reward, done, _, info = env.step(actions[0])
            buf.add(obs, nxt, np.array([actions[0]]), np.array([reward]), np.array([done]), [info])
        np.testing.assert_array_equal(buf.rewards[:4, 0], [1.5, 0, 0, 1.5])

    def test_joint_step_stores_both_views_before_terminal_reset(self):
        env = KitchenProgressEnv(teammate="selfplay", horizon=1, shaping_weight=0)
        self.addCleanup(env.close)
        model = DQN("MlpPolicy", env, replay_buffer_class=SharedReplayBuffer,
                    buffer_size=10, train_freq=1, learning_starts=10, seed=0)
        env.record_partner_transition = True
        env.partner_predict = lambda obs: 3
        env.reset(seed=0)
        initial = [env.encode_observation(i) for i in (0, 1)]
        model.learn(1)
        buf = model.replay_buffer
        self.assertEqual(buf.size(), 2)
        self.assertFalse(np.array_equal(*initial))
        for i in (0, 1):
            np.testing.assert_array_equal(buf.observations[i, 0], initial[i])
            self.assertEqual(buf.dones[i, 0], 1)
            self.assertEqual(buf.next_observations[i, 0, -1], 0)
        self.assertEqual(buf.actions[1, 0, 0], 3)
        self.assertEqual(buf.rewards[0, 0], buf.rewards[1, 0])
        env.reset(seed=0)
        env.step(int(buf.actions[0, 0, 0]))
        for i in (0, 1):
            np.testing.assert_array_equal(buf.next_observations[i, 0], env.encode_observation(i))

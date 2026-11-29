"""Expose both players in one kitchen as synchronized SB3 rollout slots."""

import numpy as np
from overcooked_ai_py.mdp.actions import Action
from stable_baselines3.common.vec_env import VecEnv

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv


class SelfPlayEnv(VecEnv):
    """Both actions are sampled from the same policy before advancing the kitchen."""

    def __init__(self, **kwargs):
        self.game = SingleAgentOvercookedEnv(teammate="stay", **kwargs)
        self.actions = None
        self.episode_return = 0.0
        super().__init__(2, self.game.observation_space, self.game.action_space)

    def reset(self):
        self.game.reset(seed=self._seeds[0], options=self._options[0])
        self._reset_seeds()
        self._reset_options()
        self.episode_return = 0.0
        self.actions = None
        return self.game.encode_observations()

    def step_async(self, actions):
        indices = np.asarray(actions).reshape(-1)
        if len(indices) != 2 or not all(self.action_space.contains(i) for i in indices):
            raise ValueError("Self-play requires two valid action indices")
        self.actions = tuple(Action.INDEX_TO_ACTION[int(i)] for i in indices)

    def step_wait(self):
        if self.actions is None:
            raise RuntimeError("Call step_async before step_wait")
        reward, terminated, truncated, info = self.game.advance_joint_action(self.actions)
        self.actions = None
        self.episode_return += reward
        observations = self.game.encode_observations()
        done = terminated or truncated
        infos = [dict(info), dict(info)]
        for slot, slot_info in enumerate(infos):
            slot_info["TimeLimit.truncated"] = truncated and not terminated
            if done:
                slot_info["terminal_observation"] = observations[slot]
        if done:
            # Report the physical episode once to SB3's logger.
            infos[0]["episode"] = {"r": self.episode_return, "l": self.game.base_env.state.timestep}
            infos[0]["final_game_stats"] = info["episode"]["ep_game_stats"]
            infos[1].pop("episode")
            self.game.reset()
            self.episode_return = 0.0
            observations = self.game.encode_observations()
        return observations, np.full(2, reward, dtype=np.float32), np.full(2, done), infos

    def close(self):
        self.game.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.game, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        if list(self._get_indices(indices)):
            setattr(self.game, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        slots = list(self._get_indices(indices))
        if not slots:
            return []
        result = getattr(self.game, method_name)(*args, **kwargs)
        return [result for _ in slots]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

"""Store both egocentric transitions from each joint kitchen step."""

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer


class SharedReplayBuffer(ReplayBuffer):
    def add(self, obs, next_obs, action, reward, done, infos):
        # Team rewards are shared unless the environment supplies role-specific shaping.
        (info,) = infos
        other_obs, other_action, other_next_obs = info["partner_transition"]
        super().add(obs, next_obs, action, reward, done, infos)
        super().add(other_obs[None], other_next_obs[None], np.array([other_action]),
                    np.asarray(info.get("partner_reward", reward)), done, infos)
        self.joint_steps = getattr(self, "joint_steps", 0) + 1

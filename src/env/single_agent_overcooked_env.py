import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box, Discrete

from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.agents.agent import GreedyHumanModel
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from src.env.teammates import GREEDY_WAIT_PROBABILITIES, GreedyWait

# 规定玩家0为学习的agent 1为greedy
def make_greedy_teammate(mlam):
    return GreedyHumanModel(mlam)

class SingleAgentOvercookedEnv(gym.Env):

    def __init__(self,
                 layout="cramped_room",
                 horizon=400,
                 shaping_weight=1.0,
                 teammate_factory=make_greedy_teammate,
                 teammate="greedy"):

        super().__init__()
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("horizon must be a positive integer")
        if teammate not in ("greedy", "stay", "random", "selfplay", *GREEDY_WAIT_PROBABILITIES):
            raise ValueError(f"Unknown teammate: {teammate}")
        if not np.isfinite(shaping_weight) or shaping_weight < 0:
            raise ValueError("shaping_weight must be finite and nonnegative")
        self.teammate_policy = teammate
        self.partner_predict = None
        self.record_partner_transition = False
        self._teammate_rng = np.random.RandomState()

        self.horizon = horizon
        self.learner_idx = 0
        self.teammate_idx = 1
        self.shaping_weight = shaping_weight

        mdp = OvercookedGridworld.from_layout_name(layout)
        self.base_env = OvercookedEnv.from_mdp(
            mdp, horizon=horizon, info_level=0
        )

        # 复用 run_greedy 的 planner 初始化方式
        if teammate in GREEDY_WAIT_PROBABILITIES:
            self.teammate = GreedyWait(self.base_env.mlam, GREEDY_WAIT_PROBABILITIES[teammate])
        else:
            self.teammate = (
                teammate_factory(self.base_env.mlam) if teammate == "greedy" else None
            )

        self.action_space = Discrete(len(Action.ALL_ACTIONS))

        # 从实际编码结果推导 shape，不手写特征维数
        example_obs = self.encode_observation()
        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=example_obs.shape,
            dtype=np.float32
        )

        self.episode_finished = True

    def set_shaping_weight(self, weight):
        """Set shaping through VecEnv.env_method, including Monitor wrappers."""
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("shaping weight must be finite and nonnegative")
        self.shaping_weight = float(weight)


    
    def encode_observations(self):
        features_by_player = self.base_env.featurize_state_mdp(
            self.base_env.state
        )

        remaining_time = (
            self.horizon - self.base_env.state.timestep
        ) / self.horizon

        times = [remaining_time] * len(features_by_player)
        return np.column_stack((features_by_player, times)).astype(np.float32)

    def encode_observation(self, player_index=None):
        index = self.learner_idx if player_index is None else player_index
        return self.encode_observations()[index]


    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.action_space.seed(seed)
            self._teammate_rng = np.random.RandomState(
                int(self.np_random.integers(0, 2**32))
            )

        # 第一版固定地图，保留已有 MDP 和 planner
        self.base_env.reset(regen_mdp=False)

        if self.teammate is not None:
            self.teammate.reset()
            self.teammate.set_agent_index(self.teammate_idx)
            self.teammate.set_mdp(self.base_env.mdp)

        self.episode_finished = False

        obs = self.encode_observation()
        info = {}

        return obs, info


    def step(self, action_index):
        if self.episode_finished:
            raise RuntimeError("Episode has ended. Call reset() before step().")

        if not self.action_space.contains(action_index):
            raise ValueError(f"Invalid action: {action_index}")

        # 两个人都基于当前状态 s_t 选择动作
        state = self.base_env.state

        learner_action = Action.INDEX_TO_ACTION[int(action_index)]

        if self.teammate_policy == "selfplay":
            partner_obs = self.encode_observation(self.teammate_idx)
            if self.partner_predict is None:
                raise RuntimeError("Bind the shared policy before stepping selfplay")
            partner_action = int(self.partner_predict(partner_obs))
            teammate_action = Action.INDEX_TO_ACTION[partner_action]
            teammate_info = {}
        elif self.teammate_policy == "stay":
            teammate_action, teammate_info = Action.STAY, {}
        elif self.teammate_policy == "random":
            teammate_action = Action.INDEX_TO_ACTION[
                int(self.np_random.integers(self.action_space.n))
            ]
            teammate_info = {}
        else:
            # Upstream Greedy uses NumPy's legacy global RNG. Isolate its state
            # so evaluation does not consume the learner's random stream.
            global_rng_state = np.random.get_state()
            np.random.set_state(self._teammate_rng.get_state())
            try:
                teammate_action, teammate_info = self.teammate.action(state)
            finally:
                self._teammate_rng.set_state(np.random.get_state())
                np.random.set_state(global_rng_state)

        # 按物理玩家编号排列，不能按调用顺序随意排列
        joint_action = [None, None]
        joint_action[self.learner_idx] = learner_action
        joint_action[self.teammate_idx] = teammate_action

        joint_infos = [{}, {}]
        joint_infos[self.teammate_idx] = teammate_info

        reward, terminated, truncated, info = self.advance_joint_action(
            tuple(joint_action), joint_infos
        )
        if self.teammate_policy == "selfplay" and self.record_partner_transition:
            info["partner_transition"] = (
                partner_obs, partner_action, self.encode_observation(self.teammate_idx)
            )
        return self.encode_observation(), reward, terminated, truncated, info

    def advance_joint_action(self, joint_action, joint_infos=None):
        """Advance one physical kitchen step with both players' decisions."""
        if self.episode_finished:
            raise RuntimeError("Episode has ended. Call reset() before stepping.")
        _, sparse_reward, done, info = self.base_env.step(
            joint_action,
            joint_agent_action_info=joint_infos
        )

        # 第一版明确采用“团队 shaping”：两人的 shaping 相加
        team_shaped_reward = sum(info["shaped_r_by_agent"])

        reward = (
            sparse_reward
            + self.shaping_weight * team_shaped_reward
        )

        # 本版约定：400 步是任务本身的终点
        terminated = bool(done)
        truncated = False
        self.episode_finished = terminated or truncated

        # 保留每一步的原始奖励，评估时不要拿混合奖励代替它
        info["sparse_reward"] = float(sparse_reward)
        info["team_shaped_reward"] = float(team_shaped_reward)
        info["shaping_weight"] = self.shaping_weight

        return float(reward), terminated, truncated, info



if __name__ == "__main__":
    env = SingleAgentOvercookedEnv()

    obs, info = env.reset(seed=0)
    print("Observation shape:", obs.shape)
    print("Observation dtype:", obs.dtype)
    print("Observation valid:", env.observation_space.contains(obs))

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    print("Action:", action)
    print("Reward:", reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)
    print("Timestep:", env.base_env.state.timestep)

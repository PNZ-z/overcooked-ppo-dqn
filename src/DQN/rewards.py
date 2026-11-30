"""Training reward and episode diagnostics for the DQN shaping comparison."""

import numpy as np
from overcooked_ai_py.mdp.actions import Action, Direction

from src.ppov2.train import EVENTS, MetricsEnv


class DQNRewardEnv(MetricsEnv):
    episode_fields = tuple(f"{role}_{event}" for role in ("learner", "teammate")
                           for event in (*EVENTS, "sparse_reward", "shaped_reward")) + (
                               "learner_weighted_shaping", "learner_rewarded_steps",
                               "learner_wall_hits", "learner_wall_penalty",
                               "learner_cooking_starts", "learner_cooking_start_reward")

    def __init__(self, *, shaping_source="team", wall_penalty=0.0,
                 cooking_start_bonus=0.0, learner_only_delivery=False, **kwargs):
        super().__init__(**kwargs)
        if shaping_source not in ("team", "learner"):
            raise ValueError("shaping_source must be team or learner")
        self.shaping_source = shaping_source
        self.learner_only_delivery = learner_only_delivery
        if not np.isfinite(wall_penalty) or wall_penalty < 0:
            raise ValueError("wall_penalty must be finite and nonnegative")
        self.wall_penalty = float(wall_penalty)
        if not np.isfinite(cooking_start_bonus) or cooking_start_bonus < 0:
            raise ValueError("cooking_start_bonus must be finite and nonnegative")
        self.cooking_start_bonus = float(cooking_start_bonus)

    def reset(self, **kwargs):
        self.weighted_shaping = 0.0
        self.rewarded_steps = 0
        self.wall_hits = 0
        self.cooking_starts = 0
        self.cooking_start_reward = 0.0
        return super().reset(**kwargs)

    def cooking_start_candidate(self, player, action):
        if action != Action.INTERACT or player.has_object():
            return None
        position = Action.move_in_direction(player.position, player.orientation)
        if self.base_env.mdp.get_terrain_type_at_pos(position) != "P":
            return None
        soup = self.base_env.state.objects.get(position)
        if soup is not None and soup.name == "soup" and soup.is_idle:
            if list(soup.ingredients) == ["onion"] * 3:
                return position
        return None

    def step(self, action_index):
        player = self.base_env.state.players[self.learner_idx]
        before = player.pos_and_or
        action = Action.INDEX_TO_ACTION[int(action_index)]
        cooking_pot = self.cooking_start_candidate(player, action)
        static_obstacle = (
            action in Direction.ALL_DIRECTIONS
            and self.base_env.mdp.get_terrain_type_at_pos(
                Action.move_in_direction(player.position, action)
            ) != " "
        )
        obs, reward, terminated, truncated, info = super().step(action_index)
        after = self.base_env.state.players[self.learner_idx].pos_and_or
        wall_hit = bool(static_obstacle and before == after)
        soup = self.base_env.state.objects.get(cooking_pot)
        cooking_started = bool(cooking_pot is not None and soup is not None and soup.is_cooking)
        cooking_reward = self.shaping_weight * self.cooking_start_bonus * cooking_started
        self.cooking_starts += int(cooking_started)
        self.cooking_start_reward += cooking_reward
        self.wall_hits += int(wall_hit)
        weighted = self.shaping_weight * float(info["shaped_r_by_agent"][self.learner_idx])
        self.weighted_shaping += weighted
        self.rewarded_steps += int(weighted + cooking_reward > 0)
        if self.shaping_source == "learner":
            reward = info["sparse_reward"] + weighted
            if self.record_partner_transition:
                info["partner_reward"] = (info["sparse_reward"] + self.shaping_weight
                                          * float(info["shaped_r_by_agent"][self.teammate_idx]))
        if self.learner_only_delivery:
            reward -= info["sparse_reward"] - info["sparse_r_by_agent"][self.learner_idx]
        penalty = self.wall_penalty * wall_hit
        reward -= penalty
        reward += cooking_reward
        info["learner_wall_hit"] = wall_hit
        info["learner_step_wall_penalty"] = penalty
        info["learner_cooking_started"] = cooking_started
        info["learner_step_cooking_reward"] = cooking_reward
        if terminated or truncated:
            info.update(info["contributions"])
            info.update(learner_weighted_shaping=self.weighted_shaping,
                        learner_rewarded_steps=self.rewarded_steps,
                        learner_wall_hits=self.wall_hits,
                        learner_wall_penalty=self.wall_penalty * self.wall_hits,
                        learner_cooking_starts=self.cooking_starts,
                        learner_cooking_start_reward=self.cooking_start_reward)
        return obs, reward, terminated, truncated, info


class KitchenProgressEnv(DQNRewardEnv):
    """Team delivery score plus discounted change in kitchen potential."""

    episode_fields = DQNRewardEnv.episode_fields + ("team_sparse_total", "progress_total")

    def __init__(self, *, gamma=0.99, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.pots = set(self.base_env.mdp.get_pot_locations())

    def reset(self, **kwargs):
        self.team_sparse_total = 0.0
        self.progress_total = 0.0
        return super().reset(**kwargs)

    def kitchen_potential(self):
        state = self.base_env.state
        total = 0
        # State objects are in the kitchen or held by one player, never both.
        for obj in [*state.objects.values(), *(p.get_object() for p in state.players if p.has_object())]:
            if obj.name != "soup":
                continue
            ingredients = obj.ingredients
            if not ingredients or any(i != "onion" for i in ingredients):
                continue
            if obj.position in self.pots and obj.is_idle:
                total += len(ingredients)
            elif len(ingredients) == 3:
                if obj.is_ready:
                    total += 5 if obj.position in self.pots else 7
                elif obj.is_cooking and obj.position in self.pots:
                    total += 4
        return total

    def step(self, action_index):
        before = self.kitchen_potential()
        obs, _, terminated, truncated, info = super().step(action_index)
        after = 0 if terminated or truncated else self.kitchen_potential()
        progress = self.gamma * after - before
        sparse = info["sparse_reward"]
        self.team_sparse_total += sparse
        self.progress_total += progress
        info["progress_reward"] = progress
        if terminated or truncated:
            info.update(team_sparse_total=self.team_sparse_total, progress_total=self.progress_total)
        return obs, sparse + progress, terminated, truncated, info

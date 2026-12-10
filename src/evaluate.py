"""Evaluate one frozen PPO or DQN checkpoint across teammate policies."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from overcooked_ai_py.mdp.actions import Action
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.utils import check_for_correct_spaces

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.env.teammates import GREEDY_WAIT_PROBABILITIES
from src.ppov2.train import EVENTS, MetricsEnv
from src.DQN.rewards import DQNRewardEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--algorithm", choices=("ppo", "dqn"), default="ppo")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=0,
                        help="DQN only: per-player uniform exploration probability for a supplemental evaluation")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--teammates", nargs="+", choices=("greedy", "stay", "random", *GREEDY_WAIT_PROBABILITIES, "selfplay"),
                        default=["greedy", "stay", "random"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Defaults to config.json beside the model")
    parser.add_argument("--contributions", action="store_true",
                        help="Include per-player cooking events and rewards in the episode CSV")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    if not 0 <= args.epsilon <= 1 or (args.epsilon and args.algorithm != "dqn"):
        parser.error("epsilon must be in [0, 1] and nonzero exploration requires DQN")
    # Require the training configuration to avoid silently evaluating a model
    # on a different layout or horizon. Future DQN runs must use the same schema.
    config_path = args.config or args.model.with_name("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["algorithm"] != args.algorithm:
        parser.error("algorithm differs from the saved training configuration")
    model = {"ppo": PPO, "dqn": DQN}[args.algorithm].load(args.model, device="cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        fields = [
            "algorithm", "model", "training_seed", "layout", "horizon", "teammate",
            "episode_seed", "steps", "sparse_reward", "team_shaped_reward",
        ]
        if args.contributions:
            fields.append("learner_interact_actions")
            if args.algorithm == "dqn":
                fields.append("learner_cooking_starts")
            fields.extend(f"{role}_{name}" for role in ("learner", "teammate")
                          for name in (*EVENTS, "sparse_reward", "shaped_reward"))
        if args.epsilon:
            fields.append("epsilon")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        env_class = MetricsEnv if args.contributions else SingleAgentOvercookedEnv
        if args.contributions and args.algorithm == "dqn":
            env_class = DQNRewardEnv
        for teammate in args.teammates:
            env = env_class(
                layout=config["layout"], horizon=config["horizon"],
                shaping_weight=0.0, teammate=teammate,
            )
            rewards = []
            def select_action(obs, role):
                if args.epsilon and streams[role].random() < args.epsilon:
                    return int(streams[role].integers(env.action_space.n))
                return int(model.predict(obs, deterministic=True)[0])

            if teammate == "selfplay":
                env.partner_predict = lambda obs: select_action(obs, 1)
            try:
                check_for_correct_spaces(env, model.observation_space, model.action_space)
                for episode in range(args.episodes):
                    episode_seed = args.seed + episode
                    streams = [np.random.default_rng(seq) for seq in
                               np.random.SeedSequence(episode_seed).spawn(2)] if args.epsilon else ()
                    obs, _ = env.reset(seed=episode_seed)
                    sparse_total = shaped_total = 0.0
                    interactions = 0
                    for steps in range(1, env.horizon + 1):
                        action = select_action(obs, 0)
                        if args.contributions and action == Action.ACTION_TO_INDEX[Action.INTERACT]:
                            interactions += 1
                        obs, _, terminated, truncated, info = env.step(action)
                        sparse_total += info["sparse_reward"]
                        shaped_total += info["team_shaped_reward"]
                        if terminated or truncated:
                            break
                    writer.writerow({
                        "algorithm": args.algorithm, "model": str(args.model.resolve()),
                        "training_seed": config["seed"], "layout": config["layout"],
                        "horizon": config["horizon"], "teammate": teammate,
                        "episode_seed": episode_seed, "steps": steps,
                        "sparse_reward": sparse_total, "team_shaped_reward": shaped_total,
                        **({"epsilon": args.epsilon} if args.epsilon else {}),
                        **({"learner_interact_actions": interactions, **info["contributions"]}
                           if args.contributions else {}),
                        **({"learner_cooking_starts": info["learner_cooking_starts"]}
                           if args.contributions and args.algorithm == "dqn" else {}),
                    })
                    rewards.append(sparse_total)
                print(f"{teammate}: sparse reward mean={np.mean(rewards):.2f}, "
                      f"std={np.std(rewards):.2f} (episodes={args.episodes})")
            finally:
                env.close()


if __name__ == "__main__":
    main()

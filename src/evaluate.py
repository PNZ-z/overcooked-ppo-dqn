"""Evaluate one frozen PPO or DQN checkpoint across teammate policies."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.utils import check_for_correct_spaces

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--algorithm", choices=("ppo", "dqn"), default="ppo")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--teammates", nargs="+", choices=("greedy", "stay", "random"),
                        default=["greedy", "stay", "random"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, help="Defaults to config.json beside the model")
    args = parser.parse_args()
    if args.episodes <= 0:
        parser.error("episodes must be positive")
    # Require the training configuration to avoid silently evaluating a model
    # on a different layout or horizon. Future DQN runs must use the same schema.
    config_path = args.config or args.model.with_name("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["algorithm"] != args.algorithm:
        parser.error("algorithm differs from the saved training configuration")
    model = {"ppo": PPO, "dqn": DQN}[args.algorithm].load(args.model, device="cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "algorithm", "model", "training_seed", "layout", "horizon", "teammate",
            "episode_seed", "steps", "sparse_reward", "team_shaped_reward",
        ])
        writer.writeheader()
        for teammate in args.teammates:
            env = SingleAgentOvercookedEnv(
                layout=config["layout"], horizon=config["horizon"],
                shaping_weight=0.0, teammate=teammate,
            )
            rewards = []
            try:
                check_for_correct_spaces(env, model.observation_space, model.action_space)
                for episode in range(args.episodes):
                    episode_seed = args.seed + episode
                    obs, _ = env.reset(seed=episode_seed)
                    sparse_total = shaped_total = 0.0
                    for steps in range(1, env.horizon + 1):
                        action, _ = model.predict(obs, deterministic=True)
                        obs, _, terminated, truncated, info = env.step(int(action))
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
                    })
                    rewards.append(sparse_total)
                print(f"{teammate}: sparse reward mean={np.mean(rewards):.2f}, "
                      f"std={np.std(rewards):.2f} (episodes={args.episodes})")
            finally:
                env.close()


if __name__ == "__main__":
    main()

"""Train DQN with a fixed teammate policy; defaults to the 400-step pipeline check."""

import argparse
import math
import json
from pathlib import Path

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from src.DQN.rewards import DQNRewardEnv, KitchenProgressEnv
from src.DQN.selfplay import SharedReplayBuffer
from src.train_ppo import ShapingSchedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total-timesteps", type=int, default=400)
    parser.add_argument("--shaping-source", choices=("team", "learner"), default="team")
    parser.add_argument("--buffer-size", type=int, default=1000)
    parser.add_argument("--teammate", choices=("greedy", "greedy_wait50", "random", "selfplay"), default="greedy")
    parser.add_argument("--reward-mode", choices=("event", "kitchen-progress"), default="event")
    parser.add_argument("--wall-penalty", type=float, default=0.0)
    parser.add_argument("--exploration-fraction", type=float, default=0.1)
    parser.add_argument("--n-steps", type=int, default=1)
    parser.add_argument("--constant-shaping", action="store_true")
    parser.add_argument("--learner-only-delivery", action="store_true")
    parser.add_argument("--cooking-start-bonus", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="New run directory")
    args = parser.parse_args()
    total_steps = args.total_timesteps
    progress = args.reward_mode == "kitchen-progress"
    selfplay = args.teammate == "selfplay"
    if selfplay and (args.n_steps != 1 or args.wall_penalty or args.cooking_start_bonus
                     or args.learner_only_delivery):
        parser.error("selfplay uses one-step replay, shared delivery and no asymmetric bonuses")
    if progress and (args.constant_shaping or args.wall_penalty or args.cooking_start_bonus
                     or args.learner_only_delivery or args.shaping_source == "learner"):
        parser.error("kitchen-progress requires shared delivery and replaces event shaping")
    if total_steps <= 64 or total_steps % 4:
        parser.error("use a budget above the 64-step warmup and divisible by train_freq (4)")
    if args.buffer_size <= 0:
        parser.error("buffer-size must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if args.n_steps <= 0 or args.n_steps > args.buffer_size:
        parser.error("n-steps must be positive and no larger than buffer-size")
    if not math.isfinite(args.wall_penalty) or args.wall_penalty < 0:
        parser.error("wall-penalty must be finite and nonnegative")
    if not math.isfinite(args.cooking_start_bonus) or args.cooking_start_bonus < 0:
        parser.error("cooking-start-bonus must be finite and nonnegative")
    if not math.isfinite(args.exploration_fraction) or not 0 < args.exploration_fraction <= 1:
        parser.error("exploration-fraction must be in (0, 1]")
    if args.output is None:
        name = f"dqn_smoke_seed{args.seed}" if total_steps == 400 else f"dqn_{total_steps}_seed{args.seed}"
        if args.shaping_source == "learner":
            name += "_learner"
        if progress:
            name += "_progress"
        if args.buffer_size != 1000:
            name += f"_buffer{args.buffer_size}"
        if args.teammate != "greedy":
            name += f"_{args.teammate}"
        if args.wall_penalty:
            name += f"_wall{args.wall_penalty}"
        if args.exploration_fraction != 0.1:
            name += f"_explore{args.exploration_fraction}"
        if args.n_steps != 1:
            name += f"_nstep{args.n_steps}"
        if args.constant_shaping:
            name += "_constant"
        if args.learner_only_delivery:
            name += "_own_delivery"
        if args.cooking_start_bonus:
            name += f"_cook{args.cooking_start_bonus}"
        args.output = Path("runs/dqn/new") / name
    args.output.mkdir(parents=True, exist_ok=False)

    env_config = dict(layout="cramped_room", horizon=400, teammate=args.teammate,
                      shaping_weight=0.0 if progress else 1.0)
    dqn_config = dict(seed=args.seed, device="cpu", buffer_size=args.buffer_size, learning_starts=64,
                      train_freq=4, gradient_steps=1, batch_size=32,
                      exploration_fraction=args.exploration_fraction,
                      n_steps=args.n_steps, gamma=0.99,
                      policy_kwargs={"net_arch": [64, 64]})
    config = {"algorithm": "dqn", "total_timesteps": total_steps,
              "shaping_decay_steps": total_steps, "shaping_source": args.shaping_source,
              **env_config, **dqn_config}
    config["reward_mode"] = args.reward_mode
    if selfplay:
        config["transitions_per_kitchen_step"] = 2
    if progress:
        config.update(shaping_source=None, shaping_decay_steps=None)
    if args.wall_penalty:
        config["wall_penalty"] = args.wall_penalty
    if args.learner_only_delivery:
        config["learner_only_delivery"] = True
    if args.constant_shaping:
        config["constant_shaping"] = True
        config["shaping_decay_steps"] = None
    if args.cooking_start_bonus:
        config["cooking_start_bonus"] = args.cooking_start_bonus
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    if progress:
        training_env = KitchenProgressEnv(gamma=dqn_config["gamma"], **env_config)
    else:
        training_env = DQNRewardEnv(
            shaping_source=args.shaping_source, learner_only_delivery=args.learner_only_delivery,
            wall_penalty=args.wall_penalty, cooking_start_bonus=args.cooking_start_bonus,
            **env_config,
        )
    if selfplay:
        training_env.record_partner_transition = True
        dqn_config["replay_buffer_class"] = SharedReplayBuffer
    env = Monitor(training_env, str(args.output / "train.monitor.csv"),
                  info_keywords=training_env.episode_fields)
    try:
        model = DQN("MlpPolicy", env, **dqn_config)
        if selfplay:
            def partner_action(obs):
                if model.num_timesteps < model.learning_starts:
                    return model.action_space.sample()
                return model.predict(obs, deterministic=False)[0]

            training_env.partner_predict = partner_action
        before = [p.detach().clone() for p in model.q_net.parameters()]
        callbacks = []
        if not args.constant_shaping and not progress:
            callbacks.append(ShapingSchedule(env_config["shaping_weight"], total_steps))
        if total_steps >= 25_000:
            callbacks.append(CheckpointCallback(save_freq=25_000, save_path=str(args.output / "checkpoints"),
                                                name_prefix="dqn"))
        model.learn(total_steps, callback=callbacks)
        changed = any(not torch.equal(old, new) for old, new in zip(before, model.q_net.parameters()))
        summary = {"actual_timesteps": model.num_timesteps, "gradient_updates": model._n_updates,
                   "online_weights_changed": changed}
        if selfplay:
            assert model.replay_buffer.joint_steps == model.num_timesteps
            summary.update(transitions_per_player=model.replay_buffer.joint_steps,
                           replay_insertions=2 * model.replay_buffer.joint_steps)
        (args.output / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if not changed or model._n_updates == 0:
            raise RuntimeError(f"DQN did not update its online network: {summary}")
        model.save(args.output / "final_model")
        print(summary)
    finally:
        env.close()


if __name__ == "__main__":
    main()

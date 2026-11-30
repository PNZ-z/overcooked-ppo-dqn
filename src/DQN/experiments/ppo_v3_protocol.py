"""DQN replication of the PPO v3 physical-step protocol (origin 13892f7)."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from src.DQN.rewards import DQNRewardEnv
from src.DQN.selfplay import SharedReplayBuffer


RUN = Path("runs/dqn/selfplay/dqn_v3_protocol_seed0")
STEPS = 100352
HORIZON = 200000


class TeamShaping(BaseCallback):
    def __init__(self, offset):
        super().__init__()
        self.offset = offset

    def _on_step(self):
        weight = max(0.0, 1 - (self.offset + self.num_timesteps) / HORIZON)
        self.training_env.env_method("set_shaping_weight", weight)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["selfplay", "greedy"])
    phase = parser.parse_args().phase
    shared = phase == "selfplay"
    offset = 0 if shared else STEPS
    parent = RUN / "selfplay/final_model.zip"
    digest = None if shared else hashlib.sha256(parent.read_bytes()).hexdigest()
    output = RUN / phase
    output.mkdir(parents=True, exist_ok=False)
    game = DQNRewardEnv(teammate=phase, shaping_source="team", shaping_weight=1-offset/HORIZON)
    game.record_partner_transition = shared
    env = Monitor(game, str(output / "train.monitor.csv"), info_keywords=game.episode_fields)
    config = dict(algorithm="dqn", seed=0, layout="cramped_room", horizon=400, teammate=phase,
                  phase_steps=STEPS, offset=offset, shaping_source="team", shaping_decay_steps=HORIZON,
                  gamma=0.99, learning_rate=0.0003, batch_size=64, buffer_size=1000, learning_starts=64,
                  net_arch=[64, 64], activation="Tanh", train_freq=4, gradient_steps=1,
                  exploration_initial_eps=1.0 if shared else 0.05, exploration_final_eps=0.05,
                  exploration_fraction=0.1, parent_sha256=digest)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    try:
        model = DQN("MlpPolicy", env, device="cpu", seed=0, learning_rate=config["learning_rate"],
                    batch_size=64, buffer_size=1000, learning_starts=64, train_freq=4, gradient_steps=1,
                    gamma=0.99, exploration_initial_eps=config["exploration_initial_eps"],
                    exploration_final_eps=0.05, exploration_fraction=0.1,
                    policy_kwargs=dict(net_arch=[64, 64], activation_fn=torch.nn.Tanh),
                    replay_buffer_class=SharedReplayBuffer if shared else None)
        if shared:
            def partner_action(obs):
                if model.num_timesteps < model.learning_starts:
                    return model.action_space.sample()
                return model.predict(obs, deterministic=False)[0]
            game.partner_predict = partner_action
        else:
            # SB3's DQN parameter archive contains both Q networks and the Adam optimizer.
            model.set_parameters(parent)
            assert model.policy.optimizer.state
        before = [p.detach().clone() for p in model.q_net.parameters()]
        model.learn(STEPS, callback=[TeamShaping(offset),
                    CheckpointCallback(save_freq=25000, save_path=str(output / "checkpoints"))])
        changed = any(not torch.equal(a, b) for a, b in zip(before, model.q_net.parameters()))
        assert changed and model.num_timesteps == STEPS and model._n_updates > 0
        if shared:
            assert model.replay_buffer.joint_steps == STEPS
        else:
            assert hashlib.sha256(parent.read_bytes()).hexdigest() == digest
        model.save(output / "final_model")
        summary = dict(kitchen_steps=STEPS, agent_transitions=STEPS * (2 if shared else 1),
                       gradient_updates=model._n_updates, end_weight=game.shaping_weight,
                       online_weights_changed=changed)
        (output / "training_summary.json").write_text(json.dumps(summary, indent=2))
        print(summary, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()

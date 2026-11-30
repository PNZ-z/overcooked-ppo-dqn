"""Replay the 400-step DQN run with python -m visualization.dqn.baselines.dqn_smoke_seed0."""

from visualization.ppo_v1 import ROOT, show_model


if __name__ == "__main__":
    show_model(ROOT / "runs/dqn/baselines/dqn_smoke_seed0", "DQN smoke (seed 0)", default_teammate="greedy")

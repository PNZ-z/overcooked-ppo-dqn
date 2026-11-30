"""Replay the solo model from the independent cooking curriculum."""

from visualization.ppo_v1 import ROOT, show_model


if __name__ == "__main__":
    show_model(ROOT / "runs/dqn/curriculum/dqn_solo_curriculum_seed0/solo", "DQN cooking curriculum", default_teammate="stay")

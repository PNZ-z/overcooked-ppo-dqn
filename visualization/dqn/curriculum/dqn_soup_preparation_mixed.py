"""Replay the three frozen policies from a one-onion start."""

import json

from stable_baselines3 import DQN

from src.DQN.experiments.soup_preparation_mixed import ROOT as RUN, MixedPreparationKitchen
from visualization.ppo_v1 import ROOT, show_model


def make_env():
    config = json.loads((ROOT / RUN / "config.json").read_text(encoding="utf-8"))
    ignition = DQN.load(ROOT / config["ignition"], device="cpu")
    delivery = DQN.load(ROOT / config["delivery"], device="cpu")
    return MixedPreparationKitchen(ignition, delivery)


def select_policy(env, preparation):
    return env.handoff_policy() or preparation


if __name__ == "__main__":
    show_model(ROOT / RUN, "DQN mixed onion preparation",
               make_env=make_env, select_policy=select_policy)

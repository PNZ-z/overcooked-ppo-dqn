"""Run each stage of the PPO v2.5 layout ablation from the repository root."""

import argparse

from src.ppov2.archive import archive
from src.ppov2.evaluate import evaluate_run
from src.ppov2.train import ROOT, train


RUN = ROOT / "runs/ppo_v2_5_seed0"
FROZEN = ROOT / "frozen/v2.5-11-27"
LAYOUT = "asymmetric_advantages"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "evaluate", "archive"))
    stage = parser.parse_args().stage
    if stage == "train":
        train(RUN, layout=LAYOUT, model_version="v2.5")
    elif stage == "evaluate":
        evaluate_run(RUN, include_v1=False)
    else:
        archive(RUN, FROZEN)


if __name__ == "__main__":
    main()

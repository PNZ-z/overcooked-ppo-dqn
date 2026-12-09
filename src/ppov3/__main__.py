"""Run PPO v3 in order: selfplay, evaluate-selfplay, finetune, evaluate-final, archive."""

import argparse
from pathlib import Path

from src.ppov2.archive import archive
from src.ppov3.evaluate import evaluate_phase
from src.ppov3.train import FROZEN, RUN, train_phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("selfplay", "evaluate-selfplay", "finetune",
                                          "evaluate-final", "archive"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--steps", type=int, default=100_000,
                        help="Requested physical kitchen steps for the training phase")
    parser.add_argument("--archive", type=Path, default=FROZEN)
    parser.add_argument("--seed", type=int, default=0, help="Training seed for both phases")
    args = parser.parse_args()
    if args.stage == "selfplay":
        train_phase(args.run.resolve(), "selfplay", args.steps, args.seed)
    elif args.stage == "finetune":
        train_phase(args.run.resolve(), "greedy", args.steps, args.seed)
    elif args.stage == "evaluate-selfplay":
        evaluate_phase(args.run, "selfplay")
    elif args.stage == "evaluate-final":
        evaluate_phase(args.run, "greedy")
    else:
        for phase in ("selfplay", "greedy"):
            archive(args.run.resolve() / phase, args.archive.resolve() / phase)


if __name__ == "__main__":
    main()

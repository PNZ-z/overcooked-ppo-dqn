"""Play archived PPO v2.5 against Greedy, with optional Stay or Random."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.ppo_v1 import show_model


if __name__ == "__main__":
    sys.argv[1:1] = ["--teammate", "greedy"]
    show_model(ROOT / "frozen/v2.5-11-27", "PPO v2.5 on Asymmetric Advantages")

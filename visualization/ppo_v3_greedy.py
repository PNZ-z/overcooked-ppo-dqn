"""Play PPO v3 after fine-tuning with Greedy."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.ppo_v1 import show_model


if __name__ == "__main__":
    show_model(ROOT / "frozen/v3-11-28/greedy", "PPO v3 after Greedy fine-tuning",
               default_teammate="greedy")

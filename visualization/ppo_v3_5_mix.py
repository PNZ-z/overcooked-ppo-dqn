"""Play PPO 3.5-mix's selected mixed-teammate checkpoint."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.ppo_v1 import show_model


if __name__ == "__main__":
    show_model(ROOT / "frozen/v3.5-mix-11-28", "PPO 3.5-mix", default_teammate="greedy")

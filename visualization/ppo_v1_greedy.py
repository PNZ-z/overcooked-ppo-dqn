"""Native animation of frozen PPO v1 paired with Greedy.

uv run python -B visualization/ppo_v1_greedy.py
"""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.ppo_v1 import show_model


if __name__ == "__main__":
    # Prepend the default; an explicit user --teammate option still takes priority.
    sys.argv[1:1] = ["--teammate", "greedy"]
    show_model(ROOT / "frozen/v1-11-23", "PPO v1")

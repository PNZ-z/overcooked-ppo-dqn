"""Native animation of the learner-only shaping PPO; default teammate is Stay.

uv run python -B visualization/ppo_learner_shaping.py
"""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.ppo_v1 import show_model


if __name__ == "__main__":
    show_model(ROOT / "runs/ppo_learner_shaping_seed0", "PPO learner shaping")

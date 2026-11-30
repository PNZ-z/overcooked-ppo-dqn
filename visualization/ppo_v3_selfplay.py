"""Play PPO v3's frozen self-play checkpoint with either PPO or Greedy."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from visualization.ppo_v1 import show_model


if __name__ == "__main__":
    show_model(ROOT / "frozen/v3-11-28/selfplay", "PPO v3 self-play checkpoint",
               default_teammate="selfplay", allow_selfplay=True)

"""Archive PPO v2 and verify the copied final model can be loaded."""

import hashlib
import json
from pathlib import Path
import shutil

from stable_baselines3 import PPO

from src.ppov2.train import ROOT


def archive(run=None, destination=None):
    run = Path(run) if run else ROOT / "runs/ppo_v2_seed0"
    destination = Path(destination) if destination else ROOT / "frozen/v2-11-27"
    names = ("final_model.zip", "config.json", "training_summary.json",
             "assessment.json", "comparison.json", "evaluation.csv")
    for name in names:
        if not (run / name).is_file():
            raise FileNotFoundError(run / name)
    destination.mkdir(parents=True, exist_ok=False)
    entries = []
    for name in names:
        source, target = run / name, destination / name
        shutil.copy2(source, target)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != hashlib.sha256(target.read_bytes()).hexdigest():
            raise RuntimeError(f"Archive checksum mismatch: {name}")
        entries.append({"file": name, "sha256": digest, "bytes": target.stat().st_size})
    model = PPO.load(destination / "final_model.zip", device="cpu")
    manifest = {"version": destination.name, "archive_date": "2026-11-27",
                "source_directory": str(run.relative_to(ROOT)), "files": entries,
                "load_verified": True, "model_timesteps": model.num_timesteps,
                "assessment": json.loads((run / "assessment.json").read_text(encoding="utf-8"))}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Archived and verified {destination}")


if __name__ == "__main__":
    archive()

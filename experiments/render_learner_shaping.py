"""Render the learner-shaping PPO with Stay using only native game graphics.

Run: uv run python -B -m experiments.render_learner_shaping
"""

import hashlib
import json
import os
from pathlib import Path


def main():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

    import cv2
    import pygame
    from overcooked_ai_py.visualization.state_visualizer import StateVisualizer
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import check_for_correct_spaces

    from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv

    root = Path(__file__).resolve().parents[1]
    directory = root / "runs/ppo_learner_shaping_seed0"
    model_path = directory / "final_model.zip"
    output = directory / "ppo_stay_native.mp4"
    preview = directory / "ppo_stay_native_step200.png"
    metadata = directory / "ppo_stay_native.json"
    for path in (output, preview, metadata):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    model = PPO.load(model_path, device="cpu")
    env = SingleAgentOvercookedEnv(layout=config["layout"], horizon=config["horizon"],
                                  teammate="stay", shaping_weight=0.0)
    visualizer = StateVisualizer(tile_size=80, is_rendering_hud=False,
                                 player_colors=["blue", "green"])
    writer = None
    sparse_total = 0.0
    frames = 0
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        obs, _ = env.reset(seed=10_000)
        for step in range(env.horizon + 1):
            surface = visualizer.render_state(env.base_env.state,
                                               env.base_env.mdp.terrain_mtx)
            frame = cv2.cvtColor(pygame.surfarray.array3d(surface).transpose(1, 0, 2),
                                 cv2.COLOR_RGB2BGR)
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                         10, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Could not initialize the MP4 encoder")
            writer.write(frame)
            frames += 1
            if step == 200:
                pygame.image.save(surface, str(preview))
            if step == env.horizon:
                break
            action = int(model.predict(obs, deterministic=True)[0])
            obs, _, terminated, truncated, info = env.step(action)
            sparse_total += info["sparse_reward"]
            if (terminated or truncated) and step + 1 != env.horizon:
                raise RuntimeError("Unexpected early episode end")
    finally:
        if writer is not None:
            writer.release()
        env.close()
        pygame.quit()

    capture = cv2.VideoCapture(str(output))
    decoded = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            decoded += 1
    finally:
        capture.release()
    assert decoded == frames == config["horizon"] + 1
    assert fps == 10
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == model_hash
    metadata.write_text(json.dumps({
        "model": str(model_path.relative_to(root)), "model_sha256": model_hash,
        "teammate": "stay", "seed": 10_000, "deterministic": True,
        "sparse_reward": sparse_total, "frames": frames, "fps": fps,
        "width": width, "height": height, "duration_seconds": frames / fps,
        "renderer": "Overcooked-AI StateVisualizer, no HUD",
    }, indent=2), encoding="utf-8")
    print(f"Saved {output}")
    print(f"Verified {frames} frames, {frames / fps:.1f}s, {width}x{height}; "
          f"sparse reward={sparse_total}")


if __name__ == "__main__":
    main()

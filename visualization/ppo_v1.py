"""Native animation of frozen PPO v1; default teammate is Stay.

uv run python -B visualization/ppo_v1.py
"""

import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.env.teammates import GREEDY_WAIT_PROBABILITIES


def show_model(model_directory, title, default_teammate="stay", *,
               allow_selfplay=False, make_env=None, select_policy=None):
    parser = argparse.ArgumentParser(description=title)
    teammates = ("stay", "greedy", "random", *GREEDY_WAIT_PROBABILITIES, "selfplay") if make_env is None else (default_teammate,)
    parser.add_argument("--teammate", choices=teammates, default=default_teammate)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--mp4", type=Path, help="Export instead of opening a window")
    args = parser.parse_args()
    if not 1 <= args.fps <= 60:
        parser.error("fps must be between 1 and 60")
    if args.mp4 and (args.mp4.exists() or args.mp4.suffix.lower() != ".mp4"):
        parser.error("MP4 output must be a new .mp4 file")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    if args.mp4:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    import pygame
    from overcooked_ai_py.mdp.actions import Action
    from overcooked_ai_py.visualization.state_visualizer import StateVisualizer
    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.utils import check_for_correct_spaces

    from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv

    config = json.loads((model_directory / "config.json").read_text(encoding="utf-8"))
    algorithm = {"ppo": PPO, "dqn": DQN}[config.get("algorithm", "ppo")]
    ppo_selfplay = args.teammate == "selfplay" and algorithm is PPO
    if ppo_selfplay and not allow_selfplay:
        parser.error("This PPO replay does not support self-play")
    pygame.init()
    model = algorithm.load(model_directory / "final_model.zip", device="cpu")
    env = (make_env() if make_env is not None else
           SingleAgentOvercookedEnv(layout=config["layout"], horizon=config["horizon"],
                                    teammate="stay" if ppo_selfplay else args.teammate,
                                    shaping_weight=0.0))
    visualizer = StateVisualizer(tile_size=80, is_rendering_hud=False,
                                 player_colors=["blue", "green"])
    if args.teammate == "selfplay" and not ppo_selfplay:
        env.partner_predict = lambda obs: model.predict(obs, deterministic=True)[0]
    writer = None
    screen = None
    total_reward = 0.0
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        obs, _ = env.reset(seed=args.seed)
        clock = pygame.time.Clock()
        paused = False
        finished = False
        while True:
            if not args.mp4:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            return
                        if event.key == pygame.K_SPACE:
                            paused = not paused
                        if event.key == pygame.K_r:
                            obs, _ = env.reset(seed=args.seed)
                            total_reward, finished, paused = 0.0, False, False

            surface = visualizer.render_state(env.base_env.state,
                                               env.base_env.mdp.terrain_mtx)
            if args.mp4:
                import cv2

                frame = cv2.cvtColor(pygame.surfarray.array3d(surface).transpose(1, 0, 2),
                                     cv2.COLOR_RGB2BGR)
                if writer is None:
                    args.mp4.parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(str(args.mp4), cv2.VideoWriter_fourcc(*"mp4v"),
                                             args.fps, surface.get_size())
                    if not writer.isOpened():
                        raise RuntimeError("Could not initialize MP4 encoding")
                writer.write(frame)
                if finished:
                    break
            else:
                if screen is None:
                    screen = pygame.display.set_mode(surface.get_size())
                    pygame.display.set_caption(f"{title} + {args.teammate} | Space pause | R replay | Esc exit")
                screen.blit(surface, (0, 0))
                pygame.display.flip()
                clock.tick(args.fps)
                if paused or finished:
                    continue

            if ppo_selfplay:
                indices, _ = model.predict(env.encode_observations(), deterministic=True)
                actions = tuple(Action.INDEX_TO_ACTION[int(i)] for i in indices)
                _, terminated, truncated, info = env.advance_joint_action(actions)
            else:
                policy = model if select_policy is None else select_policy(env, model)
                action = int(policy.predict(obs, deterministic=True)[0])
                obs, _, terminated, truncated, info = env.step(action)
            total_reward += info["sparse_reward"]
            finished = terminated or truncated
        print(f"Saved {args.mp4.resolve()}; sparse reward={total_reward}")
    finally:
        if writer is not None:
            writer.release()
        env.close()
        pygame.quit()


if __name__ == "__main__":
    show_model(ROOT / "frozen/v1-11-23", "PPO v1")

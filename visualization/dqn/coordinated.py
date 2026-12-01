"""Export a full recorded kitchen episode, including the initial state, to MP4."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import cv2
import pygame
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, OvercookedState
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer


ACTION_NAMES = ("North", "South", "East", "West", "Stay", "Interact")
EVENT_NAMES = {
    "onion_pickup": "Picked up onion", "potting_onion": "Potted onion",
    "dish_pickup": "Picked up plate", "soup_pickup": "Picked up soup",
    "soup_delivery": "Delivered soup", "ignite": "Lit pot",
}
HORIZON = 400
PANEL_WIDTH = 304


def video_writer(path, fps, size):
    # Windows Media Foundation supplies the system H.264 encoder. The repository's
    # OpenCV MP4V path also works on hosts without an H.264 encoder.
    choices = [("mp4v", cv2.CAP_ANY)]
    if os.name == "nt":
        choices.insert(0, ("avc1", cv2.CAP_MSMF))
    for tag, backend in choices:
        writer = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*tag), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError("OpenCV could not open an MP4 video encoder")


def verify_video(path, fps, size):
    capture = cv2.VideoCapture(str(path))
    try:
        if not math.isclose(capture.get(cv2.CAP_PROP_FPS), fps, abs_tol=0.01):
            raise ValueError("Unexpected playback frame rate")
        count = 0
        while True:
            ok, pixels = capture.read()
            if not ok:
                break
            if pixels.shape[:2] != (size[1], size[0]):
                raise ValueError("Unexpected decoded frame size")
            count += 1
        if count != HORIZON + 1:
            raise ValueError(f"Decoded {count} frames; expected {HORIZON + 1}")
    finally:
        capture.release()


def render_panel(panel, fonts, episode, frame, state, last_events):
    title, body, small = fonts
    panel.fill((24, 32, 41))
    primary, muted = (244, 246, 249), (178, 191, 206)

    def label(font, content, x, y, color=primary):
        panel.blit(font.render(content, True, color), (x, y))

    step = state.timestep
    partner = episode["green_policy"].title()
    label(title, f"DQN + {partner}", 18, 14)
    label(small, f"Seed {episode['seed']}   /   Step {step} of {HORIZON}", 18, 50, muted)
    progress = PANEL_WIDTH - 36
    pygame.draw.rect(panel, (58, 72, 87), (18, 81, progress, 4))
    pygame.draw.rect(panel, (203, 213, 223), (18, 81, round(progress * step / HORIZON), 4))
    label(body, f"Team score   {sum(frame['score']):g}", 18, 98)

    for i, (name, color) in enumerate((("Blue", (127, 194, 255)), ("Green", (136, 218, 171)))):
        top = 151 + i * 117
        label(body, f"{name}   {frame['score'][i]:g} pts", 18, top, color)
        action = ACTION_NAMES[frame["actions"][i]] if frame["actions"] is not None else "Start"
        player = state.players[i]
        held = player.get_object().name if player.has_object() else "empty"
        label(small, f"{action}    /    Hands: {held}", 18, top + 34, primary)
        events = frame["events"][i]
        if events:
            event = events[-1]
            description = EVENT_NAMES.get(event, event.replace("_", " ").capitalize())
            last_events[i] = f"Step {step}   {description}"
        if last_events[i]:
            label(small, last_events[i], 18, top + 59, muted)


def export(trace_path, output, fps=10):
    trace = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    episode, frames = trace["episode"], trace["frames"]
    if len(frames) != HORIZON + 1 or frames[0]["actions"] is not None:
        raise ValueError("Replay requires an initial state and 400 kitchen transitions")
    if sum(frames[-1]["score"]) != episode["team_points"]:
        raise ValueError("Final frame score disagrees with the episode score")
    output = Path(output)
    if output.suffix.lower() != ".mp4" or not 1 <= fps <= 60:
        raise ValueError("Use a .mp4 output and a frame rate from 1 to 60")
    output.parent.mkdir(parents=True, exist_ok=True)
    layout = OvercookedGridworld.from_layout_name(trace["layout"])
    pygame.init()
    try:
        visualizer = StateVisualizer(tile_size=100, is_rendering_hud=False, player_colors=["blue", "green"])
        fonts = [pygame.font.Font(visualizer.cooking_timer_font_path, size) for size in (26, 22, 16)]
        panel = pygame.Surface((PANEL_WIDTH, 400))
        size = (layout.width * visualizer.tile_size + PANEL_WIDTH, max(400, layout.height * visualizer.tile_size))
        canvas = pygame.Surface(size)
        last_events = [None, None]
        # The Windows H.264 backend may reject Unicode paths. Encode in system
        # temp, then publish atomically even if the project is on another drive.
        with tempfile.TemporaryDirectory() as pending:
            pending_path = Path(pending) / "replay.mp4"
            writer = video_writer(pending_path, fps, size)
            try:
                for step, frame in enumerate(frames):
                    state = OvercookedState.from_dict(frame["state"])
                    if state.timestep != step:
                        raise ValueError(f"Missing or out-of-order state at frame {step}")
                    kitchen = visualizer.render_state(state, layout.terrain_mtx)
                    canvas.blit(kitchen, (0, 0))
                    render_panel(panel, fonts, episode, frame, state, last_events)
                    canvas.blit(panel, (kitchen.get_width(), 0))
                    rgb = pygame.surfarray.array3d(canvas).transpose(1, 0, 2)
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            verify_video(pending_path, fps, size)
            with tempfile.TemporaryDirectory(dir=output.parent) as publish:
                staged = Path(publish) / output.name
                shutil.copyfile(pending_path, staged)
                staged.replace(output)
    finally:
        pygame.quit()
    print(f"{output} ({HORIZON + 1} decoded frames, {fps} fps, {size[0]}x{size[1]})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()
    export(args.trace, args.output, args.fps)

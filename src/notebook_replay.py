"""Play and replay games inside a notebook: agents before and after training, side by side.

Each game is played live from the standard cramped_room start with the same environment and
seeds as src.final_eval, rendered with the Overcooked state visualizer, and shown in a small
HTML player (play/pause, step slider, speed). Untrained agents use the same network
architecture as the trained ones with freshly initialized weights.
"""

import base64
from dataclasses import dataclass, field
import hashlib
import html
import json
import os
from pathlib import Path
import uuid

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import cv2
import numpy as np
import pygame
import torch
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.final_eval import AGENTS, HORIZON, LAYOUT, ROOT, build_agent


class UntrainedPPO:
    """PPO policy with the training architecture (MLP 64-64) and untouched initial weights."""

    def __init__(self, seed=0):
        from stable_baselines3 import PPO

        env = SingleAgentOvercookedEnv(layout=LAYOUT, horizon=HORIZON, teammate="stay")
        try:
            self.model = PPO("MlpPolicy", env, seed=seed, device="cpu", policy_kwargs={"net_arch": [64, 64]})
        finally:
            env.close()

    def act(self, env, obs):
        return int(self.model.predict(obs, deterministic=True)[0])


class UntrainedDQN:
    """DQN Q-network with the training architecture and freshly initialized weights."""

    def __init__(self, seed=101):
        from src.DQN.learned_policy import LearnedPolicy, network

        torch.manual_seed(seed)
        self.policy = LearnedPolicy(network())

    def act(self, env, obs):
        return int(self.policy.act(env.base_env.state))


def trained(name, frozen_root=ROOT):
    """Load a frozen agent from src.final_eval.AGENTS, e.g. "ppo_s0" or "dqn_s101"."""
    algorithm, _, relative = AGENTS[name]
    path = Path(frozen_root) / relative
    if not path.is_file():
        raise FileNotFoundError(f"{name}: {path} is missing. Frozen weights are not in git; "
                                "train or copy them into frozen/ first.")
    return build_agent(algorithm, path, name)


@dataclass
class Game:
    label: str
    teammate: str
    seed: int
    frames: list = field(repr=False)
    learner_scores: list = field(repr=False)
    teammate_scores: list = field(repr=False)

    @property
    def team_score(self):
        return self.learner_scores[-1] + self.teammate_scores[-1]

    @property
    def team_scores(self):
        return [a + b for a, b in zip(self.learner_scores, self.teammate_scores)]


def play(agent, label, teammate="stay", seed=20_000, tile_size=55):
    """Play one full game and keep a rendered frame for every state, including the start."""
    pygame.init()
    visualizer = StateVisualizer(tile_size=tile_size, is_rendering_hud=False, player_colors=["blue", "green"])
    env = SingleAgentOvercookedEnv(layout=LAYOUT, horizon=HORIZON, shaping_weight=0.0, teammate=teammate)

    def frame():
        surface = visualizer.render_state(env.base_env.state, env.base_env.mdp.terrain_mtx)
        return pygame.surfarray.array3d(surface).transpose(1, 0, 2).copy()

    def scores():
        learner, mate = env.base_env.game_stats["cumulative_sparse_rewards_by_agent"]
        return int(learner), int(mate)

    try:
        obs, _ = env.reset(seed=seed)
        frames, learner_scores, teammate_scores = [frame()], [0], [0]
        done = truncated = False
        while not (done or truncated):
            obs, _, done, truncated, _ = env.step(agent.act(env, obs))
            frames.append(frame())
            learner, mate = scores()
            learner_scores.append(learner)
            teammate_scores.append(mate)
    finally:
        env.close()
    return Game(label, teammate, seed, frames, learner_scores, teammate_scores)


def _encode(frames):
    """Store each distinct frame once (as PNG) and the sequence as indices into that list."""
    images, index, sequence = [], {}, []
    for pixels in frames:
        key = hashlib.sha1(pixels.tobytes()).hexdigest()
        if key not in index:
            ok, data = cv2.imencode(".png", cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 9])
            if not ok:
                raise RuntimeError("PNG encoding failed")
            index[key] = len(images)
            images.append("data:image/png;base64," + base64.b64encode(data.tobytes()).decode("ascii"))
        sequence.append(index[key])
    return images, sequence


def player(games, title="", fps=8, columns=None):
    """Return an HTML player that steps all games together. Display it with IPython.display.HTML."""
    if len({len(game.frames) for game in games}) != 1:
        raise ValueError("All games must have the same number of frames")
    panels = []
    for game in games:
        images, sequence = _encode(game.frames)
        panels.append({"label": game.label, "images": images, "sequence": sequence,
                       "learner": game.learner_scores, "teammate": game.teammate_scores})
    root = "replay-" + uuid.uuid4().hex[:10]
    columns = columns or len(games)
    width = games[0].frames[0].shape[1]
    # The first frame and score are written into the HTML so viewers that do not run scripts
    # (GitHub, untrusted notebooks) still show the starting kitchen.
    cells = "".join(
        f'<figure class="panel"><figcaption>{html.escape(panel["label"])}</figcaption>'
        f'<img data-panel="{i}" width="{width}" src="{panel["images"][panel["sequence"][0]]}">'
        f'<div class="score" data-score="{i}">team 0  (learner 0, teammate 0)</div></figure>'
        for i, panel in enumerate(panels))
    return f"""
<div id="{root}" class="overcooked-replay">
<style>
#{root} {{ font: 13px system-ui, -apple-system, "Segoe UI", sans-serif; color: #191919; }}
#{root} .title {{ font-weight: 600; margin: 0 0 8px; }}
#{root} .grid {{ display: grid; grid-template-columns: repeat({columns}, max-content); gap: 12px 16px; }}
#{root} .panel {{ margin: 0; }}
#{root} figcaption {{ font-weight: 600; margin-bottom: 4px; }}
#{root} img {{ display: block; image-rendering: pixelated; border-radius: 4px; }}
#{root} .score {{ color: #666666; margin-top: 4px; font-variant-numeric: tabular-nums; }}
#{root} .controls {{ display: flex; align-items: center; gap: 10px; margin-top: 10px; }}
#{root} button {{ font: inherit; padding: 3px 12px; border: 1px solid #c8c8c8; border-radius: 4px; background: #fff; cursor: pointer; }}
#{root} input[type=range].step {{ width: 320px; }}
#{root} .muted {{ color: #666666; font-variant-numeric: tabular-nums; }}
</style>
<div class="title">{html.escape(title)}</div>
<div class="grid">{cells}</div>
<div class="controls">
  <button data-action="play">Play</button>
  <input class="step" type="range" min="0" max="{len(games[0].frames) - 1}" value="0">
  <span class="muted" data-role="step"></span>
  <label class="muted">Speed <select data-role="fps">
    {"".join(f'<option value="{v}"{" selected" if v == fps else ""}>{v} steps/s</option>' for v in (2, 4, 8, 16, 32))}
  </select></label>
</div>
<script>
(function() {{
  const root = document.getElementById("{root}");
  const panels = {json.dumps(panels)};
  const last = {len(games[0].frames) - 1};
  const slider = root.querySelector("input.step");
  const button = root.querySelector("button");
  const speed = root.querySelector("select");
  const label = root.querySelector("[data-role=step]");
  let step = 0, timer = null;
  function show(i) {{
    step = i; slider.value = i; label.textContent = "step " + i + " / " + last;
    panels.forEach((p, k) => {{
      root.querySelector('img[data-panel="' + k + '"]').src = p.images[p.sequence[i]];
      root.querySelector('[data-score="' + k + '"]').textContent =
        "team " + (p.learner[i] + p.teammate[i]) + "  (learner " + p.learner[i] + ", teammate " + p.teammate[i] + ")";
    }});
  }}
  function stop() {{ clearInterval(timer); timer = null; button.textContent = "Play"; }}
  function start() {{
    if (step >= last) show(0);
    button.textContent = "Pause";
    timer = setInterval(() => {{ if (step >= last) {{ stop(); return; }} show(step + 1); }}, 1000 / Number(speed.value));
  }}
  button.addEventListener("click", () => timer ? stop() : start());
  slider.addEventListener("input", () => {{ stop(); show(Number(slider.value)); }});
  speed.addEventListener("change", () => {{ if (timer) {{ stop(); start(); }} }});
  show(0);
}})();
</script>
</div>"""

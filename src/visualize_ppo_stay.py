"""Replay the saved PPO with a Stay teammate using Overcooked-AI sprites.

Live window: uv run python -m src.visualize_ppo_stay
Offline HTML: uv run python -m src.visualize_ppo_stay --html runs/ppo_seed0/ppo_stay.html
The checkpoint was trained with Greedy; this script changes only its evaluation teammate.
"""

import argparse
import base64
import io
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path,
                        default=Path("runs/ppo_seed0/final_model.zip"))
    parser.add_argument("--config", type=Path,
                        help="Defaults to config.json beside the checkpoint")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--html", type=Path,
                        help="Export an offline replay instead of opening a window")
    args = parser.parse_args()
    if not 1 <= args.fps <= 60:
        parser.error("fps must be between 1 and 60")
    if args.html and args.html.exists():
        parser.error(f"Output already exists: {args.html}")
    if args.html and args.html.suffix.lower() != ".html":
        parser.error("HTML output must have a .html extension")

    # SDL must be configured before Overcooked imports pygame.
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    if args.html:
        os.environ["SDL_VIDEODRIVER"] = "dummy"

    import pygame
    from overcooked_ai_py.mdp.actions import Action, Direction
    from overcooked_ai_py.visualization.state_visualizer import StateVisualizer
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import check_for_correct_spaces

    from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv

    config_path = args.config or args.model.with_name("config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["algorithm"] != "ppo":
        parser.error("This viewer requires a PPO checkpoint")
    model = PPO.load(args.model, device="cpu")
    env = SingleAgentOvercookedEnv(
        layout=config["layout"], horizon=config["horizon"],
        shaping_weight=0.0, teammate="stay",
    )
    visualizer = StateVisualizer(
        width=640, tile_size=96, hud_font_size=18,
        player_colors=["blue", "green"],
    )
    action_names = {
        **Direction.DIRECTION_TO_NAME, Action.STAY: "STAY", Action.INTERACT: "INTERACT",
    }
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        obs, _ = env.reset(seed=args.seed)
        total_sparse = 0.0
        last_action = "START"
        frames = []
        # Render first, including t=0 and the final state at the full horizon.
        for step in range(env.horizon + 1):
            surface = visualizer.render_state(
                env.base_env.state, env.base_env.mdp.terrain_mtx,
                hud_data={
                    "players": "P0 PPO = blue | P1 STAY = green",
                    "step": f"{step} / {env.horizon}",
                    "sparse_return": total_sparse,
                    "ppo_last_action": last_action,
                    "seed": args.seed,
                },
            )
            buffer = io.BytesIO()
            pygame.image.save(surface, buffer, "frame.png")
            frames.append(buffer.getvalue())
            if step == env.horizon:
                break
            action, _ = model.predict(obs, deterministic=True)
            action_index = int(action)
            last_action = action_names[Action.INDEX_TO_ACTION[action_index]]
            obs, _, terminated, truncated, info = env.step(action_index)
            total_sparse += info["sparse_reward"]
            if (terminated or truncated) and step + 1 != env.horizon:
                raise RuntimeError("Episode ended before the configured horizon")

        print(f"PPO + Stay: seed={args.seed}, steps={env.horizon}, "
              f"sparse reward={total_sparse:.1f}")
        if args.html:
            encoded_frames = [base64.b64encode(frame).decode("ascii") for frame in frames]
            args.html.parent.mkdir(parents=True, exist_ok=True)
            with args.html.open("x", encoding="utf-8") as output:
                output.write(make_html(encoded_frames, args.fps, args.seed, total_sparse))
            print(f"Open this file in a browser: {args.html.resolve()}")
        else:
            show_window(pygame, frames, args.fps)
    finally:
        env.close()
        pygame.quit()


def show_window(pygame, frames, fps):
    """Play one precomputed deterministic episode without changing its actions."""
    screen = pygame.display.set_mode(pygame.image.load(io.BytesIO(frames[0])).get_size())
    pygame.display.set_caption("PPO + Stay | Space: pause | Arrows: step | R: replay | Esc: quit")
    clock = pygame.time.Clock()
    index, paused, running = 0, False, True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key in (pygame.K_RIGHT, pygame.K_LEFT):
                    paused = True
                    index = max(0, min(len(frames) - 1,
                                      index + (1 if event.key == pygame.K_RIGHT else -1)))
                elif event.key == pygame.K_r:
                    index, paused = 0, False
        screen.blit(pygame.image.load(io.BytesIO(frames[index])), (0, 0))
        pygame.display.flip()
        clock.tick(fps)
        if not paused and index < len(frames) - 1:
            index += 1


def make_html(frames, fps, seed, reward):
    """Embed rendered PNGs; playback needs neither a server nor network access."""
    return """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>PPO + Stay 回放</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{background:#17202b;color:#eee;font:16px system-ui;max-width:760px;margin:24px auto;padding:0 16px}
img{display:block;max-width:100%;margin:16px 0;border-radius:8px}
button,select{font:inherit;padding:8px;margin:4px}input{width:100%}
p{line-height:1.6}.note{color:#b8c7d9}label{white-space:nowrap}
</style>
<h1>PPO + Stay 可视化</h1>
<p>蓝色厨师 P0：冻结的 PPO；绿色厨师 P1：每步 Stay。<br>
该 PPO 与 Greedy 训练，此处只替换评估队友，动作选择为 deterministic。</p>
<p id="summary"></p><img id="frame" alt="Overcooked-AI 游戏状态">
<input id="slider" type="range" min="0" value="0" aria-label="回放步数">
<div><button id="play">播放</button><button id="back">上一步</button>
<button id="next">下一步</button><button id="restart">重播</button>
<label>速度 <select id="speed"><option>2</option><option>5</option>
<option selected>10</option><option>20</option><option>40</option></select> 步/秒</label>
<span id="position"></span></div>
<p class="note">画面由 Overcooked-AI StateVisualizer 和原始素材生成。
可拖动进度条检查移动、拿取和交互；窗口内无需重新运行模型。</p>
<script>
const frames=__FRAMES__,initialFps=__FPS__,seed=__SEED__,reward=__REWARD__;
const image=document.getElementById('frame'),slider=document.getElementById('slider');
const play=document.getElementById('play'),speed=document.getElementById('speed');
let index=0,timer=null;
slider.max=frames.length-1;
if(!Array.from(speed.options).some(o=>Number(o.value)===initialFps)){
  speed.add(new Option(initialFps,initialFps));
}
speed.value=initialFps;
document.getElementById('summary').textContent=`Seed: ${seed} | 总 sparse reward: ${reward}`;
function draw(){image.src='data:image/png;base64,'+frames[index];slider.value=index;
  document.getElementById('position').textContent=`${index} / ${frames.length-1}`;}
function pause(){clearInterval(timer);timer=null;play.textContent='播放';}
function start(){pause();if(index===frames.length-1)index=0;draw();play.textContent='暂停';
  timer=setInterval(()=>{if(index<frames.length-1){index++;draw();}
  if(index===frames.length-1)pause();},1000/Number(speed.value));}
play.onclick=()=>timer===null?start():pause();
slider.oninput=()=>{pause();index=Number(slider.value);draw();};
document.getElementById('back').onclick=()=>{pause();index=Math.max(0,index-1);draw();};
document.getElementById('next').onclick=()=>{pause();index=Math.min(frames.length-1,index+1);draw();};
document.getElementById('restart').onclick=()=>{index=0;start();};
speed.onchange=()=>{if(timer!==null)start();};draw();
</script></html>""".replace("__FRAMES__", json.dumps(frames)).replace(
        "__FPS__", str(fps)
    ).replace("__SEED__", str(seed)).replace("__REWARD__", str(reward))


if __name__ == "__main__":
    main()

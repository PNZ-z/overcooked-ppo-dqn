"""Evaluate PPO v3 phase boundaries using the same frozen-policy protocol as v2."""

import csv
import json
from pathlib import Path

from overcooked_ai_py.mdp.actions import Action
from stable_baselines3 import PPO
from stable_baselines3.common.utils import check_for_correct_spaces

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.ppov2.evaluate import assess, episode_row, evaluate_baseline, evaluate_ppo, summarize


def evaluate_self_pair(model_path, label, config):
    model = PPO.load(model_path, device="cpu")
    env = SingleAgentOvercookedEnv(layout=config["layout"], horizon=config["horizon"],
                                  teammate="stay", shaping_weight=0.0)
    rows = []
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        for seed in range(10_000, 10_020):
            env.reset(seed=seed)
            interactions = 0
            for _ in range(env.horizon):
                indices, _ = model.predict(env.encode_observations(), deterministic=True)
                actions = tuple(Action.INDEX_TO_ACTION[int(i)] for i in indices)
                interactions += int(actions[0] == Action.INTERACT)
                _, done, truncated, _ = env.advance_joint_action(actions)
                if done or truncated:
                    break
            rows.append(episode_row(env.base_env, label, "selfplay", seed, interactions))
    finally:
        env.close()
    return rows


def evaluate_phase(run, phase):
    run = Path(run)
    output = run / phase
    files = {name: output / name for name in ("evaluation.csv", "comparison.json", "assessment.json")}
    if any(path.exists() for path in files.values()):
        raise FileExistsError(f"Evaluation outputs already exist in {output}")
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    label = f"ppo_v3_{phase}"
    checkpoint = output / "final_model.zip"
    rows = evaluate_ppo(checkpoint, label, config)
    if phase == "selfplay":
        rows += evaluate_self_pair(checkpoint, label, config)
        rows += evaluate_baseline(config)
    summary = summarize(rows)
    before = run / "selfplay" / "comparison.json"
    reference = summary if phase == "selfplay" else json.loads(before.read_text(encoding="utf-8"))
    baseline = next(s for s in reference if s["model"] == "greedy_greedy")
    candidate = next(s for s in summary if s["teammate"] == "greedy" and s["model"] == label)
    assessment = assess(baseline["mean_sparse_reward"], candidate["mean_sparse_reward"],
                        candidate["active_episodes"], model_version="v3")
    assessment["phase"] = phase
    assessment["score_drop_from_greedy"] = {
        group["teammate"]: candidate["mean_sparse_reward"] - group["mean_sparse_reward"]
        for group in summary if group["teammate"] in ("stay", "random")
    }
    with files["evaluation.csv"].open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, data in (("comparison.json", summary), ("assessment.json", assessment)):
        with files[name].open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
    for group in summary:
        print(f'{group["model"]} + {group["teammate"]}: '
              f'{group["mean_sparse_reward"]:.2f} points, '
              f'{group["active_episodes"]}/{group["episodes"]} active episodes')
    print(json.dumps(assessment, indent=2), flush=True)

"""Compare frozen PPO v2, v1, and Greedy+Greedy on validation seeds only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from overcooked_ai_py.agents.agent import AgentPair, GreedyHumanModel
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from stable_baselines3 import PPO
from stable_baselines3.common.utils import check_for_correct_spaces

from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv
from src.ppov2.train import EVENTS, ROOT


def episode_row(base_env, label, teammate, seed, interactions):
    stats = base_env.game_stats
    row = {"model": label, "teammate": teammate, "episode_seed": seed,
           "steps": base_env.state.timestep,
           "sparse_reward": float(sum(stats["cumulative_sparse_rewards_by_agent"])),
           "learner_interact_actions": interactions}
    for index, role in enumerate(("learner", "teammate")):
        row[f"{role}_sparse_reward"] = float(stats["cumulative_sparse_rewards_by_agent"][index])
        row[f"{role}_shaped_reward"] = float(stats["cumulative_shaped_rewards_by_agent"][index])
        row.update({f"{role}_{event}": len(stats[event][index]) for event in EVENTS})
    row["learner_active"] = int(any(row[f"learner_{event}"] > 0 for event in
                                    ("potting_onion", "soup_pickup", "soup_delivery")))
    return row


def evaluate_ppo(path, label, config):
    model = PPO.load(path, device="cpu")
    rows = []
    for teammate in ("greedy", "stay", "random"):
        env = SingleAgentOvercookedEnv(layout=config["layout"], horizon=config["horizon"],
                                      teammate=teammate, shaping_weight=0.0)
        try:
            check_for_correct_spaces(env, model.observation_space, model.action_space)
            for seed in range(10_000, 10_020):
                obs, _ = env.reset(seed=seed)
                interactions = 0
                for _ in range(env.horizon):
                    action = int(model.predict(obs, deterministic=True)[0])
                    interactions += int(action == Action.ACTION_TO_INDEX[Action.INTERACT])
                    obs, _, terminated, truncated, _ = env.step(action)
                    if terminated or truncated:
                        break
                rows.append(episode_row(env.base_env, label, teammate, seed, interactions))
        finally:
            env.close()
    return rows


def evaluate_baseline(config):
    mdp = OvercookedGridworld.from_layout_name(config["layout"])
    env = OvercookedEnv.from_mdp(mdp, horizon=config["horizon"], info_level=0)
    pair = AgentPair(GreedyHumanModel(env.mlam), GreedyHumanModel(env.mlam))
    rows = []
    # Preserve src/baseline/run_greedy.py's AgentPair rollout, with per-episode
    # seeding to use the same validation seed list as the learned policies.
    for seed in range(10_000, 10_020):
        np.random.seed(seed)
        env.reset()
        pair.reset()
        pair.set_mdp(env.mdp)
        trajectory, _, _, _ = env.run_agents(pair, display=False)
        interactions = sum(transition[1][0] == Action.INTERACT for transition in trajectory)
        rows.append(episode_row(env, "greedy_greedy", "greedy", seed, interactions))
    return rows


def summarize(rows):
    result = []
    for label, teammate in dict.fromkeys((r["model"], r["teammate"]) for r in rows):
        group = [r for r in rows if (r["model"], r["teammate"]) == (label, teammate)]
        numeric = [key for key in group[0] if key not in ("model", "teammate", "episode_seed")]
        result.append({"model": label, "teammate": teammate, "episodes": len(group),
                       **{f"mean_{key}": float(np.mean([r[key] for r in group]))
                          for key in numeric},
                       "std_sparse_reward": float(np.std([r["sparse_reward"] for r in group])),
                       "active_episodes": sum(r["learner_active"] for r in group)})
    return result


def assess(baseline_mean, candidate_mean, active_episodes, episodes=20, *, model_version="v2"):
    score_key = "v2_mean_sparse_reward" if model_version == "v2" else "candidate_mean_sparse_reward"
    return {"baseline_mean_sparse_reward": baseline_mean,
            score_key: candidate_mean,
            "beats_baseline": candidate_mean > baseline_mean,
            "active_episodes": active_episodes, "episodes": episodes,
            "required_active_episodes": 16,
            "contribution_passed": active_episodes >= 16,
            "passed": candidate_mean > baseline_mean and active_episodes >= 16,
            "scope": "single training seed, validation seeds 10000-10019; not a final test"}


def evaluate_run(run, *, include_v1=True):
    run = Path(run)
    outputs = [run / name for name in ("evaluation.csv", "comparison.json", "assessment.json")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Evaluation outputs already exist; refusing to overwrite")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    model_version = config.get("model_version", "v2")
    label = f"ppo_{model_version}"
    rows = evaluate_baseline(config)
    if include_v1:
        rows += evaluate_ppo(ROOT / "frozen/v1-11-23/final_model.zip", "ppo_v1", config)
    rows += evaluate_ppo(run / "final_model.zip", label, config)
    with outputs[0].open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    outputs[1].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    baseline = next(s for s in summary if s["model"] == "greedy_greedy")
    candidate = next(s for s in summary if (s["model"], s["teammate"]) == (label, "greedy"))
    assessment = assess(baseline["mean_sparse_reward"], candidate["mean_sparse_reward"],
                        candidate["active_episodes"], model_version=model_version)
    outputs[2].write_text(json.dumps(assessment, indent=2), encoding="utf-8")
    for group in summary:
        print(f'{group["model"]} + {group["teammate"]}: '
              f'score={group["mean_sparse_reward"]:.2f}, '
              f'active={group["active_episodes"]}/{group["episodes"]}', flush=True)
    print(json.dumps(assessment, indent=2), flush=True)
    return assessment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/ppo_v2_seed0")
    evaluate_run(parser.parse_args().run)

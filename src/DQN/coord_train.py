"""Train a station-choice Double DQN on mixed-partner kitchen transitions."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.DQN.coord_policy import CoordPolicy, ITEMS, STATIONS, execute, network
from src.DQN.experiments.soup_preparation import TRAIN, CASES
from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv


def demonstration(key):
    mine, other, pot, collecting = key
    mine = ITEMS[mine]
    if mine == "soup":
        goal = "serve"
    elif mine == "onion":
        goal = "pot" if pot < 3 else "wait_side" if collecting and pot >= 4 else "put_down"
    elif mine == "dish":
        goal = "pot" if pot >= 4 else "put_down"
    elif pot == 3:
        goal = "pot"
    elif pot >= 4 and not collecting:
        goal = "dish"
    else:
        goal = "onion"
    return STATIONS.index(goal)


class StationEnv(SingleAgentOvercookedEnv):
    # Neither learner nor teammate uses the SB3 feature vector here. The
    # teammate still calls the project's own Greedy/Random/Stay action path.
    def encode_observation(self, player_index=None):
        return np.zeros(1, dtype=np.float32)


def rollout(env, policy, case, seed, *, demonstrate=False, replay=None):
    env.reset(seed=seed)
    env.base_env.state.players[0].update_pos_and_or(case[:2], CASES[case])
    policy.reset()
    rng = np.random.default_rng(seed)
    stat = np.zeros(2)
    key = policy.observe(env.base_env.state)
    for _ in range(env.horizon):
        label = demonstration(key)
        if replay is None:
            action = execute(env.base_env.state, label) if demonstrate else policy.action(env.base_env.state)
        else:
            choose = int(rng.integers(len(STATIONS))) if rng.random() < 0.18 else label
            action = execute(env.base_env.state, choose)
        _, _, done, truncated, info = env.step(action)
        rewards = info["sparse_r_by_agent"]
        stat += np.asarray(rewards) / 20
        next_key = policy.observe(env.base_env.state)
        if replay is not None:
            # Raw team deliveries plus a smaller learner shaping signal,
            # scaled to keep target values roughly on the demonstration-margin scale.
            reward = sum(rewards) / 20 + float(info["shaped_r_by_agent"][0]) / 25
            replay.append((policy.features(key), choose, reward, policy.features(next_key),
                           done or truncated, label))
        key = next_key
        if done or truncated:
            break
    return stat.astype(int)


def split_envs():
    return {p: StationEnv(teammate=p) for p in ("greedy", "stay", "random")}


def development(policy, envs, cases, teacher=False):
    result = {}
    for partner, env in envs.items():
        scores = np.asarray([rollout(env, policy, case, 3000 + i, demonstrate=teacher)
                             for i, case in enumerate(cases)])
        result[partner] = dict(mean_team=float(scores.sum(axis=1).mean() * 20),
                               blue=int(scores[:, 0].sum()), green=int(scores[:, 1].sum()))
    return result


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    q = network()
    model = CoordPolicy(q)
    envs = split_envs()
    cases = list(TRAIN)
    dev_cases = cases[::3]
    trace = dict(seed=args.seed, train_cases=cases, dev_cases=dev_cases, episodes=args.episodes,
                 gradient_updates=args.updates, exploration=0.18, gamma=0.93, validation={})
    try:
        print("Checking demonstrator", flush=True)
        trace["teacher"] = development(model, envs, dev_cases, teacher=True)
        print("teacher", trace["teacher"], flush=True)
        replay = []
        for i in range(args.episodes):
            env = envs[tuple(envs)[i % len(envs)]]
            rollout(env, model, cases[int(rng.integers(len(cases)))], 40000 + args.seed * 1000 + i, replay=replay)
        obs, act, reward, nxt, done, labels = [torch.from_numpy(np.asarray(col)) for col in zip(*replay)]
        act, labels = act.long(), labels.long()
        target = deepcopy(q).eval()
        optimizer = torch.optim.Adam(q.parameters(), lr=0.0015)
        label_groups = [np.flatnonzero(labels.numpy() == j) for j in range(len(STATIONS))]
        label_groups = [group for group in label_groups if len(group)]
        trace["transitions"] = len(act)
        trace["demo_label_counts"] = [int((labels == j).sum()) for j in range(len(STATIONS))]
        # Preserve rare duties such as ignition and putting down a surplus plate.
        best_key = (-1, -1)
        for step in range(1, args.updates + 1):
            ids = rng.integers(len(obs), size=128)
            demos = np.concatenate([rng.choice(g, 24) for g in label_groups])
            pred = q(obs[ids]).gather(1, act[ids, None]).squeeze(1)
            with torch.no_grad():
                greedy = q(nxt[ids]).argmax(1, keepdim=True)
                boot = target(nxt[ids]).gather(1, greedy).squeeze(1)
                y = reward[ids].float() + 0.93 * (~done[ids]) * boot
            expert_q = q(obs[demos])
            margin = 1 - F.one_hot(labels[demos], len(STATIONS)).float()
            expert_loss = ((expert_q + margin).max(1).values -
                           expert_q.gather(1, labels[demos, None]).squeeze(1)).mean()
            loss = F.smooth_l1_loss(pred, y) + expert_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 5)
            optimizer.step()
            if step % 75 == 0:
                target.load_state_dict(q.state_dict())
            if step in (args.updates // 2, args.updates):
                scores = development(model, envs, dev_cases)
                trace["validation"][step] = scores
                print(step, scores, flush=True)
                key = (min(x["mean_team"] for x in scores.values()), sum(x["mean_team"] for x in scores.values()))
                if key > best_key:
                    best_key = key
                    trace["selected_update"] = step
                    torch.save(dict(format="coord-dqn-v1", stations=STATIONS, state_dict=q.state_dict()),
                               args.output / "model.pt")
        (args.output / "training.json").write_text(json.dumps(trace, indent=2), encoding="utf-8")
    finally:
        for env in envs.values():
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/dqn/coord"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--updates", type=int, default=1800)
    train(parser.parse_args())

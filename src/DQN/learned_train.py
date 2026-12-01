"""Fit the primitive Q-function with demonstrations, replay and Double-DQN targets."""

import argparse
from collections import deque
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.DQN.learned_policy import COUNTERS, DIRS, FLOOR, POT, LearnedPolicy, encode, network, snapshot
from src.env.single_agent_overcooked_env import SingleAgentOvercookedEnv


ONIONS = ((0, 1), (4, 1))
DISH = (1, 3)
SERVE = (3, 3)
STAY, INTERACT = 4, 5
PARTNERS = ("stay", "random", "greedy")


def adjacent(pos, direction):
    dx, dy = DIRS[direction]
    return pos[0] + dx, pos[1] + dy


@lru_cache(maxsize=None)
def movement(pos, blocked):
    """Breadth-first paths to each standing tile with a possible stationary obstacle."""
    paths = {pos: ()}
    queue = deque([pos])
    while queue:
        here = queue.popleft()
        for action in (2, 3, 1, 0):
            nxt = adjacent(here, action)
            if nxt in FLOOR and nxt != blocked and nxt not in paths:
                paths[nxt] = paths[here] + (action,)
                queue.append(nxt)
    return paths


def teacher(key, pipeline=False):
    blue, face, item, green, _, _, phase, *counter_items = key
    pos, blocked = FLOOR[blue], FLOOR[green]
    paths = movement(pos, blocked)
    stored_soup = [c for c, obj in zip(COUNTERS, counter_items) if obj == 3]
    spare_counter = [c for c, obj in zip(COUNTERS[:2], counter_items) if not obj]

    if pipeline and item == 3 and phase < 3 and not stored_soup and spare_counter:
        stations = spare_counter
    elif item == 3:
        stations = [SERVE]
    elif pipeline and item == 0 and phase >= 4 and stored_soup:
        stations = stored_soup
    elif (item == 1 and phase < 3) or (item == 2 and phase >= 4) or (item == 0 and phase == 3):
        stations = [POT]
    elif item:
        # A teammate can finish the pot while we carry the last ingredient or plate.
        stations = [c for c, occupied in zip(COUNTERS, counter_items) if not occupied]
    elif phase < 3:
        stations = [*ONIONS, *(c for c, held in zip(COUNTERS, counter_items) if held == 1)]
    else:
        stations = [DISH, *(c for c, held in zip(COUNTERS, counter_items) if held == 2)]

    options = []
    for tile in FLOOR:
        for direction in range(4):
            if adjacent(tile, direction) not in stations:
                continue
            if tile not in paths:
                continue
            path = paths[tile]
            oriented = (path[-1] if path else face) == direction
            approach = path if oriented else (*path, direction)
            action = approach[0] if approach else INTERACT
            if action == INTERACT and item == 2 and phase == 4:
                action = STAY
            options.append((len(approach), action))
    if options:
        return min(options)[1]

    # When the other cook occupies the only approach, queue beside it with an exit open.
    # Staying on the left leaves the route between the pot and the hatch free.
    waiting = ((1, 1), (3, 1), (1, 2), (3, 2), (2, 2), (2, 1))
    if blocked == (1, 2):
        waiting = ((2, 2), (1, 1), (3, 2))
    elif blocked == (3, 2):
        waiting = ((3, 1), (2, 2), (1, 1))
    for tile in waiting:
        if tile in paths:
            return paths[tile][0] if paths[tile] else STAY
    return STAY


class CollectorKitchen(SingleAgentOvercookedEnv):
    """Identical game transitions and teammate RNG, skipping unused legacy observations."""

    def encode_observation(self, player_index=None):
        return np.asarray(snapshot(self.base_env.state), dtype=np.float32)


def rollout(env, case, seed, policy=None, rng=None, epsilon=0.0, pipeline=False):
    env.reset(seed=seed)
    blue = env.base_env.state.players[0]
    starts = tuple(pos for pos in FLOOR if pos != env.base_env.state.players[1].position)
    blue.update_pos_and_or(starts[case // 4], DIRS[case % 4])
    rows = []
    score = np.zeros(2)
    for _ in range(env.horizon):
        state = env.base_env.state
        before = snapshot(state)
        label = teacher(before, pipeline) if rng is not None or policy is None else None
        action = label if policy is None else policy.act(state)
        if rng is not None and rng.random() < epsilon:
            action = int(rng.integers(6))
        _, _, done, _, info = env.step(action)
        score += info["sparse_r_by_agent"]
        if rng is not None:
            after = snapshot(env.base_env.state)
            # A delivery pays both players. Small potential differences cover progress en route.
            reward = sum(info["sparse_r_by_agent"]) / 20 + 0.08 * (potential(after) - potential(before))
            rows.append((before, action, reward, after, done, label))
    return rows, score


def potential(key):
    stage = key[6]
    return stage + 6 * ((key[2] == 3) + (key[5] == 3))


def collect(envs, rng, episodes, policy=None, pipeline=False):
    replay = []
    for i in range(episodes):
        partner = PARTNERS[i % len(PARTNERS)]
        seed = int(rng.integers(300_000, 3_000_000))
        case = int(rng.integers(20))
        eps = (0, 0.05, 0.20, 0.35)[(i // len(PARTNERS)) % 4]
        batch, _ = rollout(envs[partner], case, seed, policy, rng, eps, pipeline)
        replay.extend(batch)
    return replay


def evaluate(envs, policy, pipeline=False, dev_cases=(0, 6, 11, 18), first_seed=7000):
    return {partner: float(np.mean([rollout(envs[partner], case, first_seed + i, policy, pipeline=pipeline)[1].sum()
                                    for i, case in enumerate(dev_cases)])) for partner in PARTNERS}


def synthetic(rng, count):
    # Enumerate unrelated coordinate/phase combinations to cover off-trajectory states.
    result = []
    for _ in range(count):
        blue, green = rng.choice(6, 2, replace=False)
        counter = rng.choice(4, size=len(COUNTERS), p=[.93, .035, .035, 0])
        result.append((blue, rng.integers(4), rng.integers(4), green, rng.integers(4),
                       rng.integers(4), rng.integers(6), *counter))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/dqn/learned_primitive"))
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--pipeline", action="store_true", help="Demonstrate storing the plated soup and starting the next batch before delivery")
    parser.add_argument("--all-dev-starts", action="store_true", help="Select across every legal start pose using seeds 7600 to 7619")
    parser.add_argument("--objective", choices=("combined", "margin-only", "td-only"), default="combined",
                        help="Ablate the learning objective while retaining the same rollout and label budget")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    envs = {p: CollectorKitchen(teammate=p) for p in PARTNERS}
    dev_cases = tuple(range(20)) if args.all_dev_starts else (0, 6, 11, 18)
    first_seed = 7600 if args.all_dev_starts else 7000
    records = []
    try:
        print("teacher validation", evaluate(envs, None, args.pipeline), flush=True)
        replay = collect(envs, rng, args.episodes, pipeline=args.pipeline)
        original_replay_size = len(replay)
        net = network()
        target = deepcopy(net)
        optimizer = torch.optim.Adam(net.parameters(), lr=8e-4)
        extra = synthetic(rng, 22000)
        extra_x = encode(extra)
        extra_y = torch.tensor([teacher(k, args.pipeline) for k in extra])
        best = None
        for epoch in range(5):
            obs, act, rewards, nxt, end, labels = zip(*replay)
            x, nx = encode(obs), encode(nxt)
            a, y = torch.tensor(act), torch.tensor(labels)
            r = torch.tensor(rewards, dtype=torch.float32)
            terminal = torch.tensor(end)
            for update in range(800):
                ids = rng.integers(len(replay), size=192)
                extra_ids = rng.integers(len(extra), size=96)
                q = net(x[ids])
                with torch.no_grad():
                    next_actions = net(nx[ids]).argmax(1, keepdim=True)
                    backup = r[ids] + .97 * (~terminal[ids]) * target(nx[ids]).gather(1, next_actions).squeeze(1)
                td = F.smooth_l1_loss(q.gather(1, a[ids, None]).squeeze(1), backup)
                # The large-margin demonstration term becomes zero once the choice is correct.
                both_q = torch.cat((q, net(extra_x[extra_ids])))
                both_y = torch.cat((y[ids], extra_y[extra_ids]))
                expert = both_q.gather(1, both_y[:, None]).squeeze(1)
                margins = torch.ones_like(both_q).scatter_(1, both_y[:, None], 0) * .8
                imitation = (torch.max(both_q + margins, dim=1).values - expert).mean()
                loss = {"combined": td + 3 * imitation, "margin-only": 3 * imitation,
                        "td-only": td}[args.objective]
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
                optimizer.step()
                if (update + 1) % 125 == 0:
                    target.load_state_dict(net.state_dict())
            learner = LearnedPolicy(net)
            report = evaluate(envs, learner, dev_cases=dev_cases, first_seed=first_seed)
            print(epoch, "validation", report, flush=True)
            # Protect autonomous production before maximizing the weaker moving-partner score.
            rank = (min(180, report["stay"]), min(report["greedy"], report["random"]), sum(report.values()))
            archive = {"format": "cramped-primitive-q-v1", "network": net.state_dict(), "epoch": epoch}
            if best is None or rank > best:
                best = rank
                torch.save(archive, args.output / "model.pt")
            records.append(dict(epoch=epoch, scores=report, samples=len(replay), updates=(epoch + 1) * 800))
            history = dict(seed=args.seed, pipeline=args.pipeline, teacher_episodes=args.episodes,
                           objective=args.objective, validation_cases=dev_cases, validation_first_seed=first_seed,
                           synthetic_labels=len(extra), original_replay_size=original_replay_size, validation=records)
            (args.output / "training.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            if epoch < 4:
                replay.extend(collect(envs, rng, 12, learner, args.pipeline))
    finally:
        for env in envs.values():
            env.close()


if __name__ == "__main__":
    main()

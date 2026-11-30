"""Learn one delivery with Stay, then fine-tune with Greedy after a frozen gate."""

import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.mdp.overcooked_mdp import ObjectState, SoupState
from stable_baselines3 import DQN

from src.DQN.rewards import DQNRewardEnv


ROOT = Path("runs/dqn/curriculum/dqn_solo_curriculum_seed0")
STAGES = ("held", "ready", "full", "empty")
POSITIONS = ((1, 1), (2, 1), (1, 2), (2, 2), (3, 2))
DIRECTIONS = (Direction.NORTH, Direction.SOUTH, Direction.EAST, Direction.WEST)
POT = (2, 0)


class SoloKitchen(DQNRewardEnv):
    def __init__(self, stage):
        super().__init__(teammate="stay", shaping_source="learner")
        self.stage = stage

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed)
        case = (options or {}).get("case")
        if case is None:
            case = int(self.np_random.integers(20))
        player = self.base_env.state.players[0]
        if case >= 0:
            player.update_pos_and_or(POSITIONS[case // 4], DIRECTIONS[case % 4])
        if self.stage == "held":
            player.set_object(SoupState.get_soup(player.position, num_onions=3, finished=True))
        elif self.stage in ("ready", "full"):
            cooked = self.stage == "ready"
            self.base_env.state.objects[POT] = SoupState.get_soup(POT, num_onions=3, finished=cooked)
            if cooked:
                player.set_object(ObjectState("dish", player.position))
        return self.encode_observation(), info

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)
        if info["sparse_r_by_agent"][0] > 0:
            done = self.episode_finished = True
        return obs, reward, done, truncated, info


def teacher(env):
    """One legal step on a shortest route to the next required station."""
    state = env.base_env.state
    player = state.players[0]
    held = player.get_object().name if player.has_object() else None
    pot = state.objects.get(POT)
    if held == "soup":
        target, facing = (3, 2), Direction.SOUTH
    elif held in ("dish", "onion") or (pot and pot.is_idle and len(pot.ingredients) == 3):
        target, facing = (2, 1), Direction.NORTH
    elif pot and not pot.is_idle:
        target, facing = (1, 2), Direction.SOUTH
    else:
        target, facing = (1, 1), Direction.WEST
    if player.position == target:
        action = facing if player.orientation != facing else Action.INTERACT
        if held == "dish" and pot and pot.is_cooking and player.orientation == facing:
            action = Action.STAY
        return Action.ACTION_TO_INDEX[action]
    queue = deque([(player.position, None)])
    seen = {player.position}
    while queue:
        position, first = queue.popleft()
        for direction in DIRECTIONS:
            nxt = Action.move_in_direction(position, direction)
            if nxt not in POSITIONS or nxt in seen:
                continue
            step = first if first is not None else direction
            if nxt == target:
                return Action.ACTION_TO_INDEX[step]
            seen.add(nxt)
            queue.append((nxt, step))
    raise RuntimeError("Unreachable station")


def check(model, stage):
    env = SoloKitchen(stage)
    rows = []
    for case in range(-1, 20):
        obs, _ = env.reset(seed=10000 + max(case, 0), options={"case": case})
        for step in range(1, (50 if stage == "held" else 400) + 1):
            obs, _, done, _, info = env.step(int(model.predict(obs, deterministic=True)[0]))
            if done:
                break
        rows.append(dict(case=case, steps=step, delivered=int(info["sparse_r_by_agent"][0] > 0)))
    env.close()
    return rows


def demonstrations(model, stage, rng):
    # Training-only fallback. Collect labels on successful trajectories; validation uses only the net.
    env = SoloKitchen(stage)
    observations, actions = [], []
    for episode in range(80):
        obs, _ = env.reset(seed=int(rng.integers(1000000)))
        examples = []
        for _ in range(160):
            label = teacher(env)
            examples.append((obs, label))
            # Include off-route positions/facings without randomly dropping ingredients.
            move = rng.integers(4) if rng.random() < 0.18 else label
            obs, _, done, _, info = env.step(int(move))
            if done:
                if info["sparse_r_by_agent"][0] > 0:
                    for o, a in examples:
                        observations.append(o)
                        actions.append(a)
                break
    env.close()
    if not actions:
        raise RuntimeError("No successful demonstrations")
    x = torch.as_tensor(np.stack(observations))
    y = torch.tensor(actions)
    for _ in range(1200):
        indices = rng.integers(len(y), size=128)
        scores = model.q_net(x[indices])
        loss = torch.nn.functional.cross_entropy(scores, y[indices])
        model.policy.optimizer.zero_grad()
        loss.backward()
        model.policy.optimizer.step()
    model.q_net_target.load_state_dict(model.q_net.state_dict())
    return len(y)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def save_phase(model, phase, partner):
    directory = ROOT / phase
    directory.mkdir(exist_ok=False)
    model.save(directory / "final_model")
    write_json(directory / "config.json", dict(algorithm="dqn", layout="cramped_room",
               horizon=400, seed=0, teammate=partner, phase=phase, shaping_source="learner"))


def main():
    ROOT.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(0)
    history = []
    env = SoloKitchen("held")
    model = DQN("MlpPolicy", env, seed=0, device="cpu", learning_rate=0.0005,
                buffer_size=10000, batch_size=64, learning_starts=64,
                exploration_fraction=0.5, train_freq=4, gradient_steps=1,
                target_update_interval=1000, policy_kwargs=dict(net_arch=[128, 128]))
    for stage in STAGES:
        env.stage = stage
        # Drop replay from the previous start-state distribution.
        model.replay_buffer.reset()
        model.learn(8000)
        for attempt in range(5):
            labels = demonstrations(model, stage, rng) if attempt else 0
            rows = check(model, stage)
            successes = sum(r["delivered"] for r in rows[1:])
            result = dict(stage=stage, attempt=attempt, demonstration_labels=labels,
                          standard=rows[0], varied_success=successes, cases=rows)
            history.append(result)
            write_json(ROOT / "stage_checks.json", history)
            print(stage, attempt, labels, rows[0], successes, flush=True)
            if rows[0]["delivered"] and successes >= 16:
                model.save(ROOT / (stage + "_passed"))
                break
        else:
            print("Gate closed. Greedy training skipped.", flush=True)
            return
    save_phase(model, "solo", "stay")
    # Recheck the actual reloaded archive before introducing an active partner.
    coop = DQNRewardEnv(teammate="greedy", shaping_source="learner")
    model = DQN.load(ROOT / "solo/final_model.zip", env=coop, device="cpu",
                     exploration_initial_eps=0.1)
    gate = check(model, "empty")
    assert gate[0]["delivered"] and sum(r["delivered"] for r in gate[1:]) >= 16
    parent_updates = model._n_updates
    model.learn(10000)
    assert model._n_updates > parent_updates
    save_phase(model, "coop", "greedy")
    env.close()
    coop.close()


if __name__ == "__main__":
    main()

"""A station-choice Q network and a shortest-path executor for cramped_room."""

from collections import deque
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from overcooked_ai_py.mdp.actions import Action, Direction


STATIONS = ("onion", "pot", "dish", "serve", "put_down", "wait_side")
ITEMS = (None, "onion", "dish", "soup")
POT = (2, 0)
FLOOR = frozenset((x, y) for x in (1, 2, 3) for y in (1, 2))
DIRECTIONS = (Direction.WEST, Direction.EAST, Direction.NORTH, Direction.SOUTH)
DISPENSERS = {"onion": ((0, 1), (4, 1)), "dish": ((1, 3),), "serve": ((3, 3),), "pot": (POT,)}
COUNTERS = ((1, 0), (3, 0), (0, 2), (4, 2), (2, 3))
SIDE_TILES = ((1, 1), (3, 1))
FEATURES = 2 * len(ITEMS) + 6 + 1


def held(player):
    return player.get_object().name if player.has_object() else None


def phase(state):
    pot = state.objects.get(POT)
    if pot is None:
        return 0
    if pot.is_ready:
        return 5
    if pot.is_cooking:
        return 4
    return len(pot.ingredients)


def add(position, direction):
    return position[0] + direction[0], position[1] + direction[1]


@lru_cache(maxsize=256)
def paths(start, obstacle):
    """First move and path length to every reachable floor tile."""
    best = {start: (0, Action.STAY)}
    queue = deque([start])
    while queue:
        pos = queue.popleft()
        distance, first = best[pos]
        for direction in DIRECTIONS:
            nxt = add(pos, direction)
            if nxt not in FLOOR or nxt == obstacle or nxt in best:
                continue
            best[nxt] = distance + 1, first if distance else direction
            queue.append(nxt)
    return best


@lru_cache(maxsize=8192)
def route(start, facing, obstacle, stations, park):
    best = None
    routes = paths(start, obstacle)
    for station in stations:
        for direction in ((Action.STAY,) if park else DIRECTIONS):
            tile = station[0] - direction[0], station[1] - direction[1]
            if tile not in routes:
                continue
            distance, first = routes[tile]
            if not distance:
                first = Action.STAY if park else Action.INTERACT if facing == direction else direction
            cost = distance + (0 if park else 1 + int(distance > 0 or facing != direction))
            if best is None or cost < best[0]:
                best = cost, first
    if best is not None:
        return best[1]
    # An occupied access tile is the only route to this station. Wait on an
    # outside tile, leaving the central aisle clear so the partner can exit.
    if not park:
        return route(start, facing, obstacle, SIDE_TILES, True)
    return Action.STAY


def execute(state, choice):
    blue, green = state.players
    task = STATIONS[choice]
    if task in ("onion", "dish"):
        cached = tuple(pos for pos in COUNTERS if pos in state.objects and state.objects[pos].name == task)
        targets = cached + DISPENSERS[task]
    elif task == "put_down":
        targets = tuple(pos for pos in COUNTERS if pos not in state.objects)
    elif task == "wait_side":
        targets = SIDE_TILES
    else:
        targets = DISPENSERS[task]
    motion = route(blue.position, blue.orientation, green.position, targets, task == "wait_side")
    return Action.ACTION_TO_INDEX[motion]


def network():
    return nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                         nn.Linear(64, len(STATIONS)))


class CoordPolicy:
    """Accepts the current visible state and remembers observed teammate actions."""

    def __init__(self, q):
        self.q = q
        self.reset()

    @classmethod
    def load(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["format"] != "coord-dqn-v1" or tuple(checkpoint["stations"]) != STATIONS:
            raise ValueError("Incompatible station-action checkpoint")
        q = network()
        q.load_state_dict(checkpoint["state_dict"])
        return cls(q.eval())

    def reset(self):
        self.green_potted = False
        self.previous_green = None
        self.previous_phase = 0
        self.dish_age = 0
        self.previous_step = -1
        self.choice_cache = {}

    def observe(self, state):
        blue, green = state.players
        mine, other, progress = held(blue), held(green), phase(state)
        if state.timestep != self.previous_step:
            if self.previous_green == "onion" and other is None and self.previous_phase < progress <= 3:
                self.green_potted = True
            self.dish_age = self.dish_age + 1 if other == "dish" else 0
            self.previous_step = state.timestep
            self.previous_green = other
            self.previous_phase = progress
        # If a partner keeps a plate for a long time we can still take over.
        collecting = self.green_potted and other == "dish" and self.dish_age < 32
        return ITEMS.index(mine), ITEMS.index(other), progress, int(collecting)

    @staticmethod
    def features(key):
        mine, other, progress, collecting = key
        obs = np.zeros(FEATURES, dtype=np.float32)
        obs[mine] = obs[4 + other] = obs[8 + progress] = 1
        obs[-1] = collecting
        return obs

    def action(self, state):
        key = self.observe(state)
        if key not in self.choice_cache:
            with torch.no_grad():
                self.choice_cache[key] = int(self.q(torch.from_numpy(self.features(key))).argmax())
        return execute(state, self.choice_cache[key])

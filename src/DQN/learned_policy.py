"""One frozen primitive-action Q-network for cramped_room player zero."""

import numpy as np
import torch
from torch import nn


FLOOR = tuple((x, y) for y in (1, 2) for x in (1, 2, 3))
COUNTERS = ((1, 0), (3, 0), (0, 2), (2, 3), (4, 2))
POT = (2, 0)
DIRS = ((0, -1), (0, 1), (1, 0), (-1, 0))
ITEMS = (None, "onion", "dish", "soup")
WIDTHS = (6, 4, 4, 6, 4, 4, 6, *(4 for _ in COUNTERS))
OFFSETS = np.cumsum((0, *WIDTHS[:-1]))
FEATURES = sum(WIDTHS)


def snapshot(state):
    """Encode only visible positions, orientations, inventories, pot and counter contents."""
    players = []
    for player in state.players:
        players.extend((FLOOR.index(player.position), DIRS.index(player.orientation),
                        ITEMS.index(player.held_object.name if player.has_object() else None)))
    pot = state.objects.get(POT)
    if pot is None:
        stage = 0
    elif pot.is_ready:
        stage = 5
    elif pot.is_cooking:
        stage = 4
    else:
        stage = len(pot.ingredients)
    counters = [ITEMS.index(state.objects[pos].name) if pos in state.objects else 0 for pos in COUNTERS]
    return (*players, stage, *counters)


def encode(keys):
    keys = np.asarray(keys, dtype=np.int64).reshape(-1, len(WIDTHS))
    batch = np.zeros((len(keys), FEATURES), dtype=np.float32)
    batch[np.arange(len(keys))[:, None], keys + OFFSETS] = 1.0
    return torch.from_numpy(batch)


def network():
    return nn.Sequential(nn.Linear(FEATURES, 192), nn.ReLU(), nn.Linear(192, 192), nn.ReLU(),
                         nn.Linear(192, 6))


class LearnedPolicy:
    def __init__(self, net):
        self.net = net.eval()
        self.cache = {}

    @classmethod
    def load(cls, path):
        archive = torch.load(path, map_location="cpu", weights_only=True)
        if archive["format"] != "cramped-primitive-q-v1":
            raise ValueError("Unrecognized model format")
        net = network()
        net.load_state_dict(archive["network"])
        return cls(net)

    def reset(self):
        # Stateless policy. The cache only memoizes identical network inputs.
        pass

    def act(self, state):
        key = snapshot(state)
        if key not in self.cache:
            with torch.inference_mode():
                self.cache[key] = int(self.net(encode([key])).argmax(1).item())
        return self.cache[key]

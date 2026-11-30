import unittest

import numpy as np
import torch
from gymnasium.spaces import Box, Discrete

from src.DQN.experiments.rehearsal import ReviewReplay


class ReviewReplayTest(unittest.TestCase):
    def test_quarter_batch_uses_complete_stay_transitions(self):
        buf = ReviewReplay(100, Box(0, 10, (1,), np.float32), Discrete(6), device="cpu")
        buf.add(np.array([1]), np.array([2]), np.array([3]), np.array([4]), np.array([0]), [{}])
        buf.review = tuple(torch.tensor([[v]]) for v in (5., 4, 7., 1., 8.))
        buf.review_rng = np.random.default_rng(0)
        buf.review_draws = 0
        batch = buf.sample(64)
        fields = (batch.observations, batch.actions, batch.next_observations, batch.dones, batch.rewards)
        for field, online, review in zip(fields, (1, 3, 2, 0, 4), (5, 4, 7, 1, 8)):
            self.assertTrue(torch.all(field[:48] == online))
            self.assertTrue(torch.all(field[48:] == review))
        self.assertEqual(buf.review_draws, 16)

"""Rule-based teammate variants for controlled partner experiments."""

import numpy as np
from overcooked_ai_py.agents.agent import GreedyHumanModel
from overcooked_ai_py.mdp.actions import Action


# Teammate names accepted by the environment, mapped to the per-step pause probability.
GREEDY_WAIT_PROBABILITIES = {
    "greedy_wait25": 0.25,
    "greedy_wait50": 0.50,
    "greedy_wait75": 0.75,
}


class GreedyWait(GreedyHumanModel):
    """Pause independently with a fixed probability each step; otherwise run the Greedy policy.

    Every call draws exactly one number from NumPy's legacy random state before deciding,
    so a given probability reproduces the same pauses for the same seed. The environment
    isolates that random state for this policy. Greedy's planning history advances only
    when it is allowed to act.
    """

    def __init__(self, mlam, wait_probability, **kwargs):
        if not 0.0 <= wait_probability < 1.0:
            raise ValueError("wait_probability must be in [0, 1)")
        super().__init__(mlam, **kwargs)
        self.wait_probability = wait_probability

    def reset(self):
        super().reset()
        self.forced_waits = 0

    def action(self, state):
        if np.random.random() < self.wait_probability:
            self.forced_waits += 1
            return Action.STAY, {"forced_wait": True}
        action, info = super().action(state)
        return action, {**info, "forced_wait": False}


class GreedyWait50(GreedyWait):
    """The original slow Greedy: pause on half the steps."""

    def __init__(self, mlam, **kwargs):
        super().__init__(mlam, 0.5, **kwargs)

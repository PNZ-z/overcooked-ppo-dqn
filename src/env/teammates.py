"""Rule-based teammate variants for controlled partner experiments."""

import numpy as np
from overcooked_ai_py.agents.agent import GreedyHumanModel
from overcooked_ai_py.mdp.actions import Action


class GreedyWait50(GreedyHumanModel):
    """Pause independently on half the steps; otherwise run the Greedy policy.

    The environment isolates NumPy's legacy random state for this policy.
    Greedy's planning history advances only when it is allowed to act.
    """

    def reset(self):
        super().reset()
        self.forced_waits = 0

    def action(self, state):
        if np.random.random() < 0.5:
            self.forced_waits += 1
            return Action.STAY, {"forced_wait": True}
        action, info = super().action(state)
        return action, {**info, "forced_wait": False}

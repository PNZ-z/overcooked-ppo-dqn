import csv
from pathlib import Path
import unittest

from overcooked_ai_py.mdp.actions import Action

from src.DQN.experiments.coordination_eval import CASES, ReplayKitchen, play


class CoordinationEvaluationTests(unittest.TestCase):
    def test_archived_control_and_full_replay(self):
        # A winning and a losing control catch wrong start positions and partner resets.
        archive = Path(__file__).resolve().parents[1] / "docs/experiments/dqn/cooperation_step_3000.csv"
        with archive.open(encoding="utf-8") as stream:
            controls = [r for r in csv.DictReader(stream) if r["blue_policy"] == "stay"]
        env = ReplayKitchen(teammate="greedy", shaping_weight=0)
        self.addCleanup(env.close)
        wait = Action.ACTION_TO_INDEX[Action.STAY]
        for archived in (next(r for r in controls if int(r["team_points"]) > 0),
                         next(r for r in controls if int(r["team_points"]) == 0)):
            seed = int(archived["seed"])
            case = list(CASES)[seed - 10000]
            row, frames = play(env, lambda: None, lambda state: wait, "varied", seed, case, capture=True)
            for key in ("team_points", "blue_points", "green_points", "green_onions_potted",
                        "green_soup_pickups", "blue_start_x", "blue_start_y", "blue_start_facing"):
                self.assertEqual(str(row[key]), archived[key])
            self.assertEqual([frame["state"]["timestep"] for frame in frames], list(range(401)))
            self.assertIsNone(frames[0]["actions"])
            self.assertEqual(frames[-1]["score"], [0, int(archived["team_points"])])
            self.assertEqual(sum("potting_onion" in frame["events"][1] for frame in frames),
                             row["green_onions_potted"])
            self.assertTrue(all(frame["actions"][0] == wait for frame in frames[1:]))


if __name__ == "__main__":
    unittest.main()

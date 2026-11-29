import unittest

from overcooked_ai_py.mdp.actions import Action

from src.ppov3.fine_tuning import EpisodeTeammateEnv, checkpoint_rank


class FineTuningTests(unittest.TestCase):
    def test_teammate_is_seeded_and_changes_only_at_reset(self):
        env = EpisodeTeammateEnv(0.7)
        self.addCleanup(env.close)
        stay = Action.ACTION_TO_INDEX[Action.STAY]

        def sample_episodes():
            teammates = []
            for i in range(12):
                env.reset(seed=0 if i == 0 else None)
                teammate = env.teammate_policy
                for _ in range(3):
                    env.step(stay)
                    self.assertEqual(env.teammate_policy, teammate)
                teammates.append(teammate)
            return teammates

        first = sample_episodes()
        self.assertEqual(set(first), {"stay", "greedy"})
        self.assertEqual(first, sample_episodes())

    def test_checkpoint_selection_prioritizes_retained_stay_ability(self):
        retained = {"stay_dev_passed": True, "greedy_dev_mean": 174, "stay_dev_scores": [180] * 6}
        lost = {"stay_dev_passed": False, "greedy_dev_mean": 220, "stay_standard": 0,
                "stay_dev_successes": 0}
        self.assertGreater(checkpoint_rank(retained), checkpoint_rank(lost))
        self.assertGreater(checkpoint_rank({**retained, "greedy_dev_mean": 180}), checkpoint_rank(retained))

    def test_random_variant_can_reuse_mix_episode_draws(self):
        greedy_mix = EpisodeTeammateEnv(0.7)
        random_mix = EpisodeTeammateEnv(0.7, primary_teammate="random")
        self.addCleanup(greedy_mix.close)
        self.addCleanup(random_mix.close)
        for episode in range(12):
            seed = 0 if episode == 0 else None
            greedy_mix.reset(seed=seed)
            random_mix.reset(seed=seed)
            expected = "random" if greedy_mix.teammate_policy == "greedy" else "stay"
            self.assertEqual(random_mix.teammate_policy, expected)

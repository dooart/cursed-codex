import unittest
from match_stats import MatchStats


class TestMatchStats(unittest.TestCase):
    def test_tracks_events_and_resets(self):
        stats = MatchStats()
        stats.record("Command finished (exit 0)")
        stats.record("Command finished (exit 1)")
        stats.record("Error: failed")
        stats.record("Warning: deprecated")
        stats.record("Patch applied")
        self.assertEqual(stats.goals, 1)
        self.assertEqual(stats.red_cards, 2)
        self.assertEqual(stats.yellow_cards, 1)
        self.assertEqual(stats.substitutions, 1)
        self.assertIn("Full-time whistle!", stats.full_time_summary())
        stats.record("Task started")
        self.assertEqual(stats.goals, 0)


if __name__ == "__main__":
    unittest.main()

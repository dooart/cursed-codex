import unittest
from priority_buffer import PriorityBuffer


class TestPriorityBuffer(unittest.TestCase):
    def test_high_event_buffered_and_newest_wins(self):
        buf = PriorityBuffer()
        self.assertEqual(buf.acquire_or_buffer("Running: pytest"), "Running: pytest")
        self.assertIsNone(buf.acquire_or_buffer("Agent: thinking"))
        self.assertIsNone(buf.acquire_or_buffer("Command finished (exit 1)"))
        self.assertIsNone(buf.acquire_or_buffer("Error: boom"))
        self.assertEqual(buf.release_and_pop(), "Error: boom")
        self.assertIsNone(buf.release_and_pop())
        self.assertEqual(buf.acquire_or_buffer("Task started"), "Task started")


if __name__ == "__main__":
    unittest.main()

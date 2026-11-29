import unittest
from event_filter import summarize


class TestSummarizeExitCode(unittest.TestCase):
    def test_exit_code_zero(self):
        self.assertEqual(
            summarize({"type": "exec_command_end", "exit_code": 0}),
            "Command finished (exit 0)",
        )

    def test_exit_code_camel_case_zero(self):
        self.assertEqual(
            summarize({"type": "exec_command_end", "exitCode": 0}),
            "Command finished (exit 0)",
        )

    def test_exit_code_nonzero(self):
        self.assertEqual(
            summarize({"type": "exec_command_end", "exit_code": 1}),
            "Command finished (exit 1)",
        )

    def test_exit_code_missing(self):
        self.assertEqual(
            summarize({"type": "exec_command_end"}),
            "Command finished (exit ?)",
        )


if __name__ == "__main__":
    unittest.main()

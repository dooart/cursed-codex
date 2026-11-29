import os
import tempfile
import unittest
from audio_player import detect_player, select_stinger


class TestAudioPlayer(unittest.TestCase):
    def test_detect_player_returns_list_or_none(self):
        player = detect_player()
        self.assertTrue(player is None or isinstance(player, list))

    def test_select_stinger_when_file_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            whistle = os.path.join(tmp, "whistle.wav")
            open(whistle, "wb").close()
            self.assertEqual(select_stinger("Task started", stinger_dir=tmp), whistle)
            self.assertIsNone(select_stinger("Agent: hello", stinger_dir=tmp))


if __name__ == "__main__":
    unittest.main()

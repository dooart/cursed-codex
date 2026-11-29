import unittest
from personas import get_persona, parse_persona_arg


class TestPersonas(unittest.TestCase):
    def test_get_persona_default_and_unknown(self):
        ray = get_persona("ray")
        self.assertEqual(ray["llm_module"], "07_direct")
        with self.assertRaises(ValueError):
            get_persona("nonexistent")

    def test_parse_persona_arg(self):
        self.assertEqual(parse_persona_arg([]), "ray")
        self.assertEqual(parse_persona_arg(["--persona", "f1_engineer"]), "f1_engineer")


if __name__ == "__main__":
    unittest.main()

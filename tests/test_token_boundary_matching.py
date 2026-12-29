"""Containment must respect token boundaries: "cat" is not "category".

Substring matching between query words and stored words answers a question the user did
not ask, and it is invisible: the reply looks like a normal hit.
"""
import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP


class TokenBoundaryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.engine = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "s.json")
        self.engine.remember("The category is hardware.")
        self.engine.remember("Our portfolio holds three funds.")

    def test_a_word_inside_a_longer_word_is_not_a_match(self) -> None:
        for question in ("What is the cat?", "What does the port hold?"):
            result = self.engine.recall(question)
            self.assertTrue(result["abstained"], question)
            self.assertEqual(result["hits"], [], question)

    def test_an_inflected_form_still_matches(self) -> None:
        result = self.engine.recall("What are the categories?")
        self.assertFalse(result["abstained"], "plural should still match the stored singular")


if __name__ == "__main__":
    unittest.main()

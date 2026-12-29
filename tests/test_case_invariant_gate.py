"""The entity gate must not depend on how the question was typed.

Today entities are read from capitalised tokens only, so the same question in lowercase
gets no entity gate at all. That is a behaviour difference the caller cannot see and did
not ask for.
"""
import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP


class CaseInvariantGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.engine = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "s.json")
        self.engine.remember("Nexus runs on port 8080.")
        self.engine.remember("The design review is tracked as PRJ-330.")

    def test_the_same_question_gets_the_same_answer_in_any_case(self) -> None:
        capitalised = self.engine.recall("What does Nexus use?")
        lowercase = self.engine.recall("what does nexus use?")
        self.assertEqual(capitalised["abstained"], lowercase["abstained"])
        self.assertEqual([h["text"] for h in capitalised["hits"]], [h["text"] for h in lowercase["hits"]])

    def test_lowercase_still_gates_on_the_entity(self) -> None:
        # "design review" is a different subject's attribute: the gate must keep it out
        # whether or not the user capitalised the name.
        for question in ("What port does Nexus use?", "what port does nexus use?"):
            result = self.engine.recall(question)
            texts = [h["text"] for h in result["hits"]]
            self.assertNotIn("The design review is tracked as PRJ-330.", texts, question)


if __name__ == "__main__":
    unittest.main()

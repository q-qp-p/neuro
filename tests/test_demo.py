"""`neuro-mcp --demo` is the first thing a stranger runs, so it must work with no client.

It has to answer one question, abstain on the other, and leave the user's own store alone.
"""
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from brain_memory.mcp_server import run_demo


class DemoTest(unittest.TestCase):
    def test_demo_answers_one_question_and_abstains_on_the_other(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(run_demo(), 0)
        text = out.getvalue()
        self.assertIn("saved: The Kestrel project ships on 14 March.", text)
        self.assertIn("The Kestrel project ships on 14 March.", text.split("ask 1:")[1])
        self.assertIn("returned nothing", text)
        self.assertIn("closest line", text)
        # The abstention is the punchline, so it comes last.
        self.assertLess(text.index("ask 1:"), text.index("ask 2:"))

    def test_demo_does_not_touch_the_users_store(self) -> None:
        home_store = Path.home() / ".neuro" / "memory.json"
        before = home_store.read_bytes() if home_store.exists() else None
        with redirect_stdout(io.StringIO()):
            run_demo()
        after = home_store.read_bytes() if home_store.exists() else None
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()

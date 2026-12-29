"""`neuro-mcp --print-config` must hand a user a block they can paste, not a placeholder.

The failure this prevents: a client config with "command": "neuro-mcp", which raises
FileNotFoundError because GUI clients do not inherit a shell PATH.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brain_memory.mcp_server import print_config_block


class PrintConfigTest(unittest.TestCase):
    def test_block_carries_an_absolute_path_and_the_mcp_servers_shape(self) -> None:
        out = print_config_block()
        command = out["block"]["mcpServers"]["neuro"]["command"]
        self.assertTrue(Path(command).is_absolute(), command)
        self.assertNotEqual(command, "neuro-mcp")
        json.dumps(out)  # printable as JSON, which is the whole interface

    def test_a_detected_client_gets_the_same_block_with_its_config_path(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            cursor = Path(home) / ".cursor"
            cursor.mkdir()
            (cursor / "mcp.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(Path, "home", return_value=Path(home)):
                out = print_config_block()
            labels = [c["client"] for c in out["detected_clients"]]
            self.assertIn("Cursor", labels)
            entry = out["detected_clients"][labels.index("Cursor")]
            self.assertEqual(entry["config_path"], str(cursor / "mcp.json"))
            self.assertEqual(entry["config"]["mcpServers"]["neuro"], out["block"]["mcpServers"]["neuro"])

    def test_no_client_detected_still_prints_a_usable_block(self) -> None:
        with tempfile.TemporaryDirectory() as home:
            with mock.patch.object(Path, "home", return_value=Path(home)):
                out = print_config_block()
            self.assertEqual(out["detected_clients"], [])
            self.assertIn("claude mcp add neuro", out["note"])


if __name__ == "__main__":
    unittest.main()

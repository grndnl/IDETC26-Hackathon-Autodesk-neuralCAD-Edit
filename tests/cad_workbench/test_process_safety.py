from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.cad_workbench.process_safety import BoundedStringIO, read_capped_text


class ProcessSafetyTests(unittest.TestCase):
    def test_bounded_buffer_reports_truncation_without_growing(self) -> None:
        buffer = BoundedStringIO(5)

        self.assertEqual(buffer.write("abcdefgh"), 8)

        self.assertEqual(buffer.getvalue(), "abcde")
        self.assertIn("output truncated", buffer.captured())

    def test_capped_file_read_retains_only_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "stream.txt"
            path.write_text("abcdefgh", encoding="utf-8")

            value = read_capped_text(path, 5)

        self.assertTrue(value.startswith("abcde"))
        self.assertIn("output truncated", value)


if __name__ == "__main__":
    unittest.main()

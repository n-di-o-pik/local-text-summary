import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from local_summary import MAX_INPUT_BYTES, summarize, tokenize


ROOT = Path(__file__).resolve().parents[1]


class SummaryTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(summarize(" \n "), [])

    def test_verbatim_and_source_order(self):
        text = "Cats sleep indoors. Cats enjoy quiet rooms. Rockets reach orbit."
        selected = summarize(text, 2)
        self.assertEqual([s.index for s in selected], [0, 1])
        for sentence in selected:
            self.assertIn(sentence.text, text)
            self.assertGreater(sentence.score, 0)
            self.assertLessEqual(sentence.score, 1.00000001)

    def test_duplicates(self):
        selected = summarize("Hello world.\nHello world.\nOther sentence.", 10)
        self.assertEqual([s.index for s in selected], [0, 2])

    def test_stop_words_only(self):
        self.assertEqual([s.index for s in summarize("The and. Le et.", 1)], [0])

    def test_accents_and_case(self):
        self.assertEqual(tokenize("Les ÉLÈVES aiment l'école."), ["élèves", "aiment", "l", "école"])

    def test_deterministic(self):
        text = "First topic. Second idea. Third example."
        self.assertEqual(summarize(text, 2), summarize(text, 2))

    def test_invalid_counts(self):
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                summarize("A sentence.", count)

    def cli(self, *args, data=b"A short sentence. Another short sentence."):
        return subprocess.run([sys.executable, str(ROOT / "local_summary.py"), *args],
                              input=data, capture_output=True, cwd=ROOT)

    def test_cli_json_stdin(self):
        result = self.cli("-", "--json", "-n", "1", data="Une école ouverte.\nUne école locale.".encode())
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(len(output["sentences"]), 1)
        self.assertIn("école", output["sentences"][0]["text"])

    def test_cli_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.txt"
            path.write_text("Bonjour tout le monde.", encoding="utf-8")
            result = self.cli(str(path))
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.decode().strip(), "Bonjour tout le monde.")

    def test_cli_invalid_input(self):
        for args, data in [((), b"\xff"), (("--sentences", "0"), b"text"),
                           (("missing-input.txt",), b""), ((), b"x" * (MAX_INPUT_BYTES + 1))]:
            with self.subTest(args=args, length=len(data)):
                result = self.cli(*args, data=data)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn(b"Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()

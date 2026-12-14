# -*- coding: utf-8 -*-
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "examples", "run_sample.py")


class SamplePipelineTest(unittest.TestCase):
    def test_sample_runs_and_returns_nonempty_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "output.json")
            subprocess.check_call([sys.executable, SCRIPT, "--out", out])
            with open(out, encoding="utf-8") as f:
                result = json.load(f)
        self.assertEqual(result["n_questions"], 4)
        self.assertEqual(len(result["rows"]), 4)
        for row in result["rows"]:
            self.assertTrue(row["gold"])
            self.assertTrue(row["predicted"])
            self.assertGreater(row["recall"], 0.0)


if __name__ == "__main__":
    unittest.main()

"""unittest entry for the eval_arc_batched.py CPU checks (make verify discovers tests/test_*.py)."""
import subprocess
import sys
import unittest
from pathlib import Path


class EvalArcBatched(unittest.TestCase):
    def test_cpu_checks(self):
        script = Path(__file__).resolve().with_name("eval_arc_batched_checks.py")
        done = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr[-2000:])
        self.assertIn("ok", done.stdout)


if __name__ == "__main__":
    unittest.main()

"""MODEL_ZOO.md must match what tools/make_model_zoo.py generates from the committed result files."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_model_zoo_up_to_date():
    r = subprocess.run([sys.executable, "tools/make_model_zoo.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

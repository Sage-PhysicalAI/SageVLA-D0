import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_portable_kernel_arithmetic_in_triton_interpreter():
    pytest.importorskip("triton")
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": str(root / "src"),
           "OMP_NUM_THREADS": "1"}
    completed = subprocess.run([sys.executable, str(Path(__file__).with_name("interpreter_cases.py"))],
                               env=env, capture_output=True, text=True, timeout=90)
    assert completed.returncode == 0, completed.stdout + completed.stderr

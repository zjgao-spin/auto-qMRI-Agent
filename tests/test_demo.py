import subprocess
import sys
from pathlib import Path


def test_run_demo_fast():
    root = Path(__file__).resolve().parents[1]
    out = root / "output_test"
    cmd = [
        sys.executable,
        str(root / "scripts" / "run_demo.py"),
        "--out",
        str(out),
        "--no-mrzero",
        "--phantom",
        "circular",
        "--seed",
        "0",
    ]
    subprocess.run(cmd, check=True, cwd=root, timeout=120)
    assert (out / "metrics.json").is_file()
    assert (out / "figures" / "maps.png").is_file()
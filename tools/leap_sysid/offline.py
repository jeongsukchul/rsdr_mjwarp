"""Run the offline package only. No serial SDK needed."""

from pathlib import Path
import subprocess, sys

root = Path(__file__).resolve().parent
for command in [
    "audit.py",
    "calibration/verify_id13.py",
    "fit.py",
    "compare.py",
    "sim/shadow.py",
    "sim/shadow.py --sim --attempts 4",
    "sim/shadow.py --cube --attempts 4",
    "checks.py",
]:
    print(command, flush=True)
    subprocess.run([sys.executable, "-B", *command.split()], cwd=root, check=True)

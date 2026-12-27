"""Balanced warm-code crossover for an idle Q45_PIPELINE=bench deployment."""
import json
import pathlib
import subprocess
import sys

bench = pathlib.Path(__file__).with_name("bench.py")
url, *args = sys.argv[1:]
modes = list(map(int, args)) or [0, 1, 4, 5, 2, 16]
reference = {}
for i in range(4):
    job = f"code{i}"
    # Rotate the order and reverse it in the second block.
    order = modes[i:] + modes[:i]
    for mode in order + order[::-1]:
        line = subprocess.check_output(
            [sys.executable, str(bench), url, str(mode), job], text=True)
        row = json.loads(line)
        print(line, end="", flush=True)
        if row["cached"] != row["prompt"]:
            raise SystemExit(f"Non-warm run {job} mode {mode}")
        if reference.setdefault(job, row["digest"]) != row["digest"]:
            raise SystemExit(f"Output changed for {job} mode {mode}")

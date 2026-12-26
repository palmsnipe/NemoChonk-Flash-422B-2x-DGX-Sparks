"""Longer sampled coding waves, without storing or executing generated code."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "q45/replay"))
import probe

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("url")
parser.add_argument("--extra", action="store_true")
args = parser.parse_args()
sys.path.insert(0, str(args.root / "q26/bench"))
import bench

probe.b = bench
bench.base = args.url.rstrip("/")
bench.args = argparse.Namespace(temp=0, save=None, timeout=300)
jobs = [
    "merge timestamped event queues, remove duplicate IDs and support window filters",
    "parse a CSV file incrementally with quoted newlines and escaped quotes",
    "implement a capacity-limited LRU cache with an optional time to live",
    "resolve package dependencies in topological order and explain cycles",
    "construct a radix tree for prefix completion and removal by key",
    "compute a shortest route on a weighted grid avoiding obstacles",
    "schedule jobs on a pool of workers with deadlines and backpressure",
    "combine sorted streams with lookahead and cancellation by source",
]
prompts = [
    bench.chat(
        f"Project {i}. Write a complete Python 3 module to {job}. "
        "Include type hints and six unit tests. Return only Python source.",
        256,
    )
    for i, job in enumerate(jobs)
]
probe.wave(
    "prime-extra" if args.extra else "prime", [dict(p, max_tokens=16) for p in prompts]
)
orders = [(8, 4), (4, 8)] if args.extra else [(1, 2, 4, 8), (8, 4, 2, 1), (4, 1, 8, 2)]
for j, order in enumerate(orders, 3 if args.extra else 0):
    for n in order:
        probe.wave(
            f"code-{n}-{j}",
            [
                dict(p, temperature=0.6, top_p=0.95, seed=4567 + 8 * j + i)
                for i, p in enumerate(prompts[:n])
            ],
        )

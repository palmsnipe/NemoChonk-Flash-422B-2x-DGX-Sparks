"""Measure production verification width using cumulative counters on an idle pair."""
import argparse
from pathlib import Path
import sys
import json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("url")
args = parser.parse_args()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'replay'))
sys.path.insert(0, str(args.root / 'q26/bench'))
import probe
import bench

probe.b = bench
bench.base = args.url.rstrip('/')
bench.args = argparse.Namespace(temp=0, save=None, timeout=300)


def measure(label, prompts, widths, temp, top_p):
    probe.wave(label + "-prime", [dict(p, max_tokens=8) for p in prompts])
    for n in widths:
        jobs = [dict(p, temperature=temp, top_p=top_p, seed=1024+i, max_tokens=96)
                for i, p in enumerate(prompts[:n])]
        name = f"{label}-{n}"
        before = bench.metrics()
        probe.wave(name, jobs)
        after = bench.metrics()
        prefix = f"mtp_wide{n}_"
        counts = {item: int(after[prefix + item + "_total"] - before[prefix + item + "_total"])
                  for item in ("rounds", "drafts", "accepted")}
        if after["requests_started_total"] - before["requests_started_total"] != n:
            raise RuntimeError("Competing traffic during measurement")
        print(json.dumps(dict(name=name + "-counters", **counts)), flush=True)


measure("short", [bench.chat(f"Team {i}. " + bench.job("code", i % 4, i // 4), 96)
                  for i in range(8)], [5, 6, 7, 8], 0.6, 0.95)
measure("entropy", [bench.chat(f"Archive {i}. Invent 100 distinct names for fantasy planets. "
                               "Use unusual spellings. Output only the names, one per line.", 96)
                    for i in range(8)], [5, 6, 7, 8], 1.0, 1.0)
measure("archive", probe.archive(8192), [8], 0.6, 0.95)

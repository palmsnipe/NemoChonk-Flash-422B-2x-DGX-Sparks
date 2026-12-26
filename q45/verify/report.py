"""Compare production-mode depth, latency and throughput without lab overrides."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

NAMES = [f"{kind}-{n}" for kind in ("short", "entropy") for n in range(5, 9)] + ["archive-8"]


def load(directory, label):
    waves = {}
    with (directory / f"{label}-trace.jsonl").open() as f:
        for line in f:
            wave = json.loads(line)
            if wave["name"] in waves:
                raise ValueError("Repeated wave")
            waves[wave["name"]] = wave
    return waves


def measure(waves, name):
    width = int(name.split("-")[-1])
    wave = waves[name]
    rows = wave["rows"]
    counts = waves[name + "-counters"]
    rounds = counts["rounds"]
    if rounds <= 0 or not (0 <= counts["accepted"] <= counts["drafts"]):
        raise ValueError(f"Missing or invalid full-width counters for {name}")
    depth = counts["drafts"] / (rounds * width)
    if not (1 <= depth <= 24 // width - 1):
        raise ValueError("Depth exceeds arena")
    answers = {r["input_hash"]: (r["output_hash"], r["output"], r["finish"]) for r in rows}
    if len(answers) != width or len(rows) != width:
        raise ValueError(f"Unexpected width in {name}")
    hits = sum(r["cached"] == r["prompt"] for r in rows)
    if name != "archive-8" and hits != width:
        raise ValueError(f"Incomplete prompt reuse in {name}")
    for r in rows:
        if not 0 <= r["cached"] <= r["prompt"] or r["output"] < 1 or r["finish"] not in ("length", "stop"):
            raise ValueError(f"Invalid response in {name}")
    gap = statistics.median(r["p95gap"] * 1000 for r in rows)
    return answers, (hits, rounds, round(depth, 4), round(gap, 3), wave["tps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("reference")
    parser.add_argument("candidate")
    args = parser.parse_args()
    runs = [load(args.directory, label) for label in (args.reference, args.candidate)]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["wave", "matches", "ref_full_hits", "graph_full_hits", "ref_rounds", "graph_rounds", "ref_depth",
                     "graph_depth", "ref_gap95_ms", "graph_gap95_ms", "ref_tps", "graph_tps"])
    for name in NAMES:
        (a, ref), (b, graph) = [measure(data, name) for data in runs]
        if a != b:
            raise SystemExit(f"Output or input drift for {name}")
        writer.writerow([name, len(a), *(v for pair in zip(ref, graph) for v in pair)])


if __name__ == "__main__":
    main()

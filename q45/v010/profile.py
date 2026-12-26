"""Summarize trial 10 CUDA events. Durations on concurrent streams overlap."""
import csv
import re
import statistics
import sys
from collections import defaultdict


def summarize(lines):
    groups = defaultdict(list)
    layers = defaultdict(float)
    for line in lines:
        if not line.startswith(("[D10]", "[PREFILL_PROF_EV ", "[MOE_NS ")):
            continue
        data = {k: float(v) for k, v in re.findall(r"(\w+)=(-?[0-9.]+)", line)}
        if line.startswith("[D10]"):
            # This workload uses three archive lengths, each with short private suffixes.
            length = min((16384, 65536, 131072), key=lambda x: abs(x - data["pos"]))
            if abs(length - data["pos"]) > 1024:
                continue
            for metric in ("trunk", "head", "draft"):
                groups["decode", length, int(data["n"]), int(1-data["g"]), metric].append(data[metric])
        elif line.startswith("[MOE_NS "):
            for metric in ("route", "w1", "w2_reduce", "prep_rot", "gate_down"):
                layers[metric] += data[metric] / 1e6
        else:
            if data["drop"]:
                raise ValueError("Dropped events")
            if data["B"] == 7168:
                length = "early" if data["off"] < 65536 else "late"
                for metric in ("total", "exl3_b1", "dsa", "mqa", "gdp", "join", "ar1", "ar2", "mtp"):
                    groups["prefill", length, 1, 0, metric].append(data[metric])
                for metric, value in layers.items():
                    groups["experts", length, 1, 0, metric].append(value)
            layers.clear()
    if {key[0] for key in groups} != {"decode", "prefill", "experts"}:
        raise ValueError("Incomplete profiling log")
    return groups


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Provide rank 0 and rank 1 logs in order")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("rank", "phase", "context", "width", "sampled", "metric", "count", "median_ms"))
    for rank, path in enumerate(sys.argv[1:]):
        with open(path) as lines:
            for key, values in sorted(summarize(lines).items()):
                writer.writerow((rank, *key, len(values), round(statistics.median(values), 3)))

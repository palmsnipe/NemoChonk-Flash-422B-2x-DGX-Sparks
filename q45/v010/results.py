"""Compare controlled Q45 waves, rejecting incomplete or unmatched captures."""
import argparse
import csv
import json
from pathlib import Path
import sys


def expected(subset):
    if subset == "entropy":
        yield "prime-entropy", 8
        for i in range(3):
            yield f"repeat-entropy-{i}", 8
        return
    if subset == "checks":
        for i in range(8):
            yield f"cold-independent-{i}", 1
        for n in (1, 2, 4, 8):
            for kind in ("independent", "random"):
                yield f"repeat-{kind}-{n}", n
        return
    yield "agents", 8
    if subset == "wide":
        return
    for n in range(5, 9):
        yield f"copy-{n}", n
    for size in (16384, 65536, 131072):
        yield f"cold-{size}", 1
        yield f"prime-{size}", 8
        for kind in ("code", "sampled"):
            for n in (1, 2, 4, 8):
                for suffix in (("", "-r1", "-r2") if n == 8 else ("",)):
                    yield f"repeat-{kind}-{size}-{n}{suffix}", n


def read(path, subset):
    waves = [json.loads(line) for line in path.read_text().splitlines()]
    result = {w["name"]: w for w in waves}
    layout = dict(expected(subset))
    if len(waves) != len(result) or layout.keys() != result.keys():
        raise ValueError(f"{path} contains duplicate, missing or extra waves")
    for name, n in layout.items():
        w = result[name]
        rows = w["rows"]
        if len(rows) != n or any(r["output"] < 1 or r["finish"] not in ("length", "stop") for r in rows):
            raise ValueError(f"{path} incomplete response in {name}")
        if name.startswith("cold-") and w["cached"]:
            raise ValueError(f"{path} unexpected reuse in {name}")
        if name.startswith("repeat-") and w["prompt"] != w["cached"]:
            raise ValueError(f"{path} incomplete reuse in {name}")
        if subset == "all" and name.startswith("cold-") and w["prompt"] != int(name.split("-")[1]):
            raise ValueError(f"{path} wrong prompt length in {name}")
        if subset != "checks" and name.startswith(("copy-", "agents", "cold-")) and not w["ok"]:
            raise ValueError(f"{path} failed answer in {name}")
    return result


def main(paths, subset):
    control = read(paths[0], subset)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("build", "wave", "clients", "matches", "output", "cached", "prompt", "peak",
                     "median_ttft_ms", "last_ttft_ms", "prefill_tps", "decode_tps", "drafted", "accepted",
                     "eight_rounds", "eight_drafts", "input_hashes", "output_hashes"))
    for path in paths:
        for name, w in read(path, subset).items():
            baseline = control[name]["rows"]
            rows = w["rows"]
            if [r["input_hash"] for r in rows] != [r["input_hash"] for r in baseline]:
                raise ValueError(f"{path} different input in {name}")
            matches = sum(a["output_hash"] == b["output_hash"] for a, b in zip(baseline, rows))
            spec = w["speculation"]
            wide = w["wide"].get("8", {})
            writer.writerow((path.stem, name, len(rows), matches, sum(r["output"] for r in rows),
                             w["cached"], w["prompt"], w["peak_decoding"], round(1000*w["ttft"], 3),
                             round(1000*w["last_first"], 3), round(w["engine_pf"], 2) if w["engine_pf"] else "",
                             w["tps"] if name.startswith("repeat-") else "", spec["mtp_drafted_total"],
                             spec["mtp_accepted_total"], wide.get("rounds", ""), wide.get("drafts", ""),
                             " ".join(r["input_hash"] for r in rows), " ".join(r["output_hash"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="JSONL captured by eight-v010, control first")
    parser.add_argument("--subset", choices=("all", "checks", "wide", "entropy"), default="all")
    args = parser.parse_args()
    main(args.paths, args.subset)

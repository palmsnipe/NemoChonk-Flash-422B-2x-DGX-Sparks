"""Validate matched Q45 eight-ablation runs. Write individual measurements as CSV."""
import argparse
import csv
import json
import sys
from pathlib import Path


def schedule(copy):
    if copy:
        yield "warm-context-copy", 8
    for length, orders in (
        (65536, ((1, 2, 4, 8), (8, 4, 2, 1), (2, 1, 8, 4), (8, 1), (1, 8))),
        (64768, ((1, 8), (8, 1), (1, 8))),
    ):
        if copy and length != 65536:
            break
        if not copy and length == 65536:
            yield "retrieve-65536", 8
        if copy:
            length = "copy"
        else:
            yield f"prime-{length}", 8
        for rep, order in enumerate(orders):
            for n in order:
                yield f"repeat-{length}-{n}-{rep}", n


def read(path, copy):
    with path.open(encoding="utf-8") as f:
        waves = [json.loads(line) for line in f]
    if [(w["name"], len(w["rows"])) for w in waves] != list(schedule(copy)):
        raise ValueError(f"{path} has incomplete or reordered waves")
    if not copy and (waves[0]["ok"] is not True or waves[0]["cached"] != 0):
        raise ValueError(f"{path} expected eight correct cold retrievals")
    for w in waves:
        name = w["name"]
        rows = w["rows"]
        if name.startswith("repeat-"):
            if w["cached"] != w["prompt"] or w["peak_decoding"] != len(rows):
                raise ValueError(f"{path} {name} was cold or did not reach full width")
            if copy and w["ok"] is not True:
                raise ValueError(f"{path} {name} incorrect copy")
            lo = 65665 if copy else int(name.split("-")[1]) + 52
            if any(r["output"] != 96 or r["prompt"] not in (lo, lo + 1) for r in rows):
                raise ValueError(f"{path} {name} unexpected prompt or output length")
    return waves


def hashes(wave, field):
    return [r[field] for r in wave["rows"]]


def compare(tag, baseline, candidate):
    for a, b in zip(baseline, candidate):
        name = a["name"]
        if name == "warm-context-copy":
            continue
        if (a["cached"], a["prompt"]) != (b["cached"], b["prompt"]):
            raise ValueError(f"{tag} {name} different cache state")
        if hashes(a, "input_hash") != hashes(b, "input_hash"):
            raise ValueError(f"{tag} {name} different prompts")
        if not name.startswith("repeat-"):
            continue
        _, target, width, rep = name.split("-")
        out = hashes(b, "output_hash")
        matches = sum(x == y for x, y in zip(hashes(a, "output_hash"), out))
        s = b["speculation"]
        yield [tag, target, width, rep, b["cached"], b["tps"], round(1000*b["ttft"], 3),
               s["decode_rounds_total"], s["mtp_drafted_total"], s["mtp_accepted_total"],
               matches, " ".join(out)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", action="store_true", help="compare eight-ablation-copy runs")
    tags = ("stable", "topk", "grid", "both")
    for tag in tags:
        parser.add_argument(tag, type=Path)
    args = parser.parse_args()
    baseline = read(args.stable, args.copy)
    rows = []
    for tag in tags:
        rows.extend(compare(tag, baseline, read(getattr(args, tag), args.copy)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["mode", "archive", "clients", "repeat", "cached", "decode_tps",
                     "median_ttft_ms", "rounds", "drafts", "accepted",
                     "matches_stable", "output_hashes"])
    writer.writerows(rows)
    different = sum(int(row[2]) - row[-2] for row in rows)
    if different:
        sys.exit(f"{different} timed output hashes differed from stable")


if __name__ == "__main__":
    main()

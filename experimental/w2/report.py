import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("--candidate", choices=["w2", "traffic", "adaptive"], default="w2")
parser.add_argument(
    "--reverse", action="store_true", help="Include a second, candidate-first block"
)
args = parser.parse_args()
root = args.root.resolve()
candidate = args.candidate


def load(d):
    data = {}
    blocks = (
        ["matrix", "boundary", "extra"]
        if candidate == "adaptive"
        else ["matrix", "extra", "boundary"]
    )
    if args.reverse:
        blocks.append("reverse")
    for f in blocks:
        for line in (root / d / (f + ".jsonl")).read_text().splitlines():
            w = json.loads(line)
            assert w["name"] not in data
            data[w["name"]] = w
    return data


a, b = load("baseline"), load(candidate)
assert list(a) == list(b)
print("identical wave order", len(a))
groups = defaultdict(list)
comp = defaultdict(lambda: [0, 0])


def sig(r):
    return tuple(r[k] for k in ("output_hash", "output", "finish", "calls", "think"))


with (root / "paired.csv").open("x") as f:
    out = csv.writer(f, lineterminator="\n")
    out.writerow(
        [
            "name",
            "requests",
            "same_output",
            "baseline_tps",
            f"{candidate}_tps",
            "delta_pct",
            "baseline_accepted",
            f"{candidate}_accepted",
            "baseline_drafts",
            f"{candidate}_drafts",
            "baseline_cached",
            f"{candidate}_cached",
            "baseline_tokens",
            f"{candidate}_tokens",
        ]
    )
    for name, base in a.items():
        other = b[name]
        ar, br = base["rows"], other["rows"]
        n = len(ar)
        assert n == len(br)
        for i, (r, s) in enumerate(zip(ar, br)):
            assert (r["input_hash"], r["prompt"]) == (s["input_hash"], s["prompt"]), (
                name,
                i,
            )
        same = sum(sig(r) == sig(s) for r, s in zip(ar, br))
        kind = "code" if name.startswith("code-") else "control"
        comp[kind][0] += same
        comp[kind][1] += n
        if same != n:
            print(
                "output drift",
                name,
                [i for i, (r, s) in enumerate(zip(ar, br)) if sig(r) != sig(s)],
            )
        x, y = base["tps"], other["tps"]
        if kind == "code":
            assert all(r["cached"] == r["prompt"] for r in ar + br)
            groups[n].append((x, y))
        out.writerow(
            [
                name,
                n,
                same,
                x,
                y,
                round(100 * (y / x - 1), 3),
                base["accepted"],
                other["accepted"],
                base["drafted"],
                other["drafted"],
                *[
                    sum(r[k] for r in rows)
                    for k in ("cached", "output")
                    for rows in (ar, br)
                ],
            ]
        )
for key, c in comp.items():
    print(key, c)
for n, w in sorted(groups.items()):
    x, y = map(st.median, zip(*w))
    expected = 5 if n in (4, 8) else 3
    if args.reverse:
        expected += 3 if n in (4, 8) else 2
    assert len(w) == expected
    print(
        n,
        x,
        y,
        round(100 * (y / x - 1), 2),
        [round(100 * (t / s - 1), 2) for s, t in w],
    )
for d in ("baseline", candidate):
    for node in ("head", "worker"):
        if not (root / d / (node + ".mem")).is_file():
            continue
        print(
            d,
            node,
            "GiB min",
            round(
                min(
                    int(r.split()[1])
                    for r in (root / d / (node + ".mem")).read_text().splitlines()
                )
                / 1048576,
                3,
            ),
        )

if any(matched != count for matched, count in comp.values()):
    raise SystemExit("Replay drift detected. See paired.csv for affected waves.")

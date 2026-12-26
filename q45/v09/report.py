"""Compare two eight-v09 JSONL captures. Only export aggregate, non-content data."""
import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import median


def read(path):
    data = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["name"] in data:
            raise ValueError(f"duplicate wave {row['name']}")
        data[row["name"]] = row
    return data


def diff(ref, test):
    for name, run in test.items():
        if name.startswith("prime-"):
            continue
        base = ref[name]
        clients = len(run["rows"])
        if [x["input_hash"] for x in base["rows"]] != [x["input_hash"] for x in run["rows"]]:
            raise ValueError(f"mismatched inputs for {name}")
        exact = sum(a["output_hash"] == b["output_hash"] for a, b in zip(base["rows"], run["rows"]))
        if name.startswith(("copy-", "retrieve-")) and not (base["ok"] and run["ok"]):
            raise ValueError(f"missing reference answers for {name}")
        yield name, clients, exact, base, run


def depth(row, n):
    w = row["wide"].get(str(n))
    if w and w["rounds"]:
        return round(w["drafts"] / (n * w["rounds"]), 3)
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["wave", "clients", "same_output", "control_tps", "trial_tps",
                  "control_ttft_ms", "trial_ttft_ms", "control_cached", "trial_cached",
                  "control_depth", "trial_depth", "trial_peak", "expected_checked"])
    groups = {}
    for name, n, exact, base, run in diff(read(args.control), read(args.trial)):
        out.writerow([name, n, exact, base["tps"], run["tps"], round(base["ttft"] * 1000, 3),
                      round(run["ttft"] * 1000, 3), base["cached"], run["cached"],
                      depth(base, n), depth(run, n), run["peak_decoding"], bool(run["ok"])])
        group = name.rsplit("-", 1)[0] if name.startswith(("repeat-", "sampled-")) else name
        groups.setdefault(group, []).append((base["tps"], run["tps"], exact, n))
    for group, values in groups.items():
        base, run, same, n = zip(*values)
        a, b = median(base), median(run)
        print(f"{group}  {a:.2f} -> {b:.2f} tok/s  {b/a-1:+.1%}  "
              f"same outputs {sum(same)}/{sum(n)}", file=sys.stderr)


if __name__ == "__main__":
    main()

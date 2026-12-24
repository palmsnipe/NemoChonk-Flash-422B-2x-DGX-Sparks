"""Compare complete, uncontaminated eight-context runs and emit CSV."""
import argparse
import csv
import json
import sys


def read(path):
    with open(path, encoding="utf-8") as f:
        waves = [json.loads(line) for line in f]
    expected = []
    for length in (4096, 65536, 131072):
        expected.extend([f"retrieve-{length}", f"prime-{length}"])
        expected.extend(f"decode-{length}-{n}" for n in (1, 2, 4, 8))
    if [w["name"] for w in waves] != expected:
        raise ValueError(f"{path} has incomplete or reordered waves")
    for w in waves:
        name = w["name"]
        n = int(name.split("-")[-1]) if name.startswith("decode") else 8
        if len(w["rows"]) != n:
            raise ValueError(f"{name} missing rows")
        if name.startswith("retrieve") and w["ok"] is not True:
            raise ValueError(f"{name} failed retrieval")
        if name.startswith("decode"):
            if w["cached"] != w["prompt"] or w["peak_decoding"] != n:
                raise ValueError(f"{name} was cold or did not reach expected width")
            if any(r["output"] != 96 for r in w["rows"]):
                raise ValueError(f"{name} did not generate 96 tokens per client")
    return waves


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline")
    p.add_argument("candidate")
    args = p.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["wave", "matches", "clients", "cached", "prompt",
                     "base_ttft_ms", "new_ttft_ms", "base_decode_tps",
                     "new_decode_tps", "delta_pct"])
    mismatches = 0
    for a, b in zip(read(args.baseline), read(args.candidate)):
        name = a["name"]
        if (a["cached"], a["prompt"]) != (b["cached"], b["prompt"]):
            raise ValueError(f"{name} different cache state")
        pairs = list(zip(a["rows"], b["rows"]))
        if any(x["input_hash"] != y["input_hash"] for x, y in pairs):
            raise ValueError(f"{name} different inputs")
        hits = sum(x["output_hash"] == y["output_hash"] for x, y in pairs)
        mismatches += len(pairs) - hits
        rates = [a["tps"], b["tps"], round(100 * (b["tps"] / a["tps"] - 1), 2)]
        writer.writerow([name, hits, len(pairs), a["cached"], a["prompt"],
                         round(a["ttft"] * 1000, 2), round(b["ttft"] * 1000, 2),
                         *(rates if name.startswith("decode") else ["", "", ""])])
    if mismatches:
        sys.exit(f"{mismatches} output hashes differed")


if __name__ == "__main__":
    main()

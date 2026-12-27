"""Compare full SSE outputs with the first fixed-seed control for each test."""
import csv
import json
import sys
from pathlib import Path

COUNTERS = (
    "gap_count", "drafted_total", "accepted_total", "q45_depth_trials_total",
    "q45_depth_rollbacks_total", "q45_prefill_yields_total", "q45_copy_rounds_total",
    "q45_copy_drafts_total", "q45_copy_matches_total", "mtp_wide8_rounds_total",
)


def report(paths, output):
    known = {}
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow([
        "suite", "mask", "job", "n", "max_tokens_seen", "decode_tps", "wall_s",
        "max_ttft_ms", "max_gap_ms", "cached", "matching", "correct", *COUNTERS,
    ])
    for path in paths:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            job = r["job"]
            limit = max(r["tokens"])
            # Separate warm-ups without treating a shorter response as a new test.
            key = (job, r["n"], limit == 12)
            if r["mode"] in (-1, 0) and not job.startswith("mixed"):
                known.setdefault(key, r["hashes"])
            matched = ""
            if key in known:
                pairs = zip(known[key], r["hashes"], strict=True)
                matched = sum(a == b for a, b in pairs)
            # Tool arguments are buffered, not streamed as individual tokens.
            rate = "" if job == "tool" else r["tps"]
            score = sum(r["correct"]) if job == "rewrite" else ""
            writer.writerow([
                path.stem, r["mode"], job, r["n"], limit, rate, r["wall"],
                max(r["ttft_ms"]), r["gap_ms"], r["cached"], matched, score,
                *(int(r["stats"].get(k, 0)) for k in COUNTERS),
            ])


if __name__ == "__main__":
    report(map(Path, sys.argv[1:]), sys.stdout)

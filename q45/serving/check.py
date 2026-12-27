"""Fail if any control diverges, or a requested experiment was never active."""
import csv
import sys

with open(sys.argv[1], newline="") as f:
    rows = list(csv.DictReader(f))

checks = {
    "1": ["gap_count", "accepted_total", "drafted_total"],
    "2": ["q45_depth_trials_total", "q45_prefill_yields_total"],
    "4": ["q45_copy_drafts_total", "q45_copy_matches_total"],
    "8": [],
}
for mask, keys in checks.items():
    enabled = [r for r in rows if r["mask"] == mask]
    if not enabled or any(not any(int(r[k]) > 0 for r in enabled) for k in keys):
        raise SystemExit(f"Missing coverage for mask {mask}")
if not any(r["job"] == "tool" and r["mask"] == "8" for r in rows):
    raise SystemExit("Missing guarded tool requests")
if not any(r["job"] == "rewrite" and r["mask"] == "4" for r in rows):
    raise SystemExit("Missing edit acceptance check")
for i, r in enumerate(rows, 2):
    if not r["job"].startswith("mixed") and r["matching"] != r["n"]:
        raise SystemExit(f"Output mismatch at CSV line {i}")
    if r["job"] == "rewrite" and r["correct"] != r["n"]:
        raise SystemExit(f"Rewrite mismatch at CSV line {i}")
print(f"Checked {len(rows)} waves including controls and warmups")

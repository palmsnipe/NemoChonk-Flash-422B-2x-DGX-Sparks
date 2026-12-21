"""Aggregate quantization diagnostics. All reported errors are NMSE, not perplexity."""

import csv
import statistics
import sys
from pathlib import Path

from geometry import WIDTHS
from stage import verify


def summary(root):
    for layer, width in WIDTHS.items():
        shards = [
            verify(root / f"pruned-{layer}-{i}.safetensors", layer, i)
            for i in range(0, 512, 16)
        ]
        rows = [r for shard in shards for r in shard]
        samples = [shard[0] for shard in shards]
        yield {
            "layer": layer,
            "width": width,
            "experts": len(rows),
            "sampled_experts": len(samples),
            "bytes_saved_per_rank": (7168 - width) * 256 * (2 * 1536 * 3 // 8 + 4),
            "w1_max": max(r["w1"] for r in rows),
            "w2_max": max(r["w2"] for r in rows),
            "prune_only_max": max(r["prune_only"] for r in samples),
            "baseline_mean": statistics.mean(r["mia"] for r in samples),
            "trial_mean": statistics.mean(r["trial"] for r in samples),
        }


if __name__ == "__main__":
    rows = list(summary(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

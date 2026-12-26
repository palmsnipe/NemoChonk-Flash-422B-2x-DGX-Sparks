"""Group paired isolated kernel times by projection and local routing."""

import csv
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
records = []
for rank in (0, 1):
    with (root / f"pair{rank}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 46 or any(int(r["rank"]) != rank for r in rows):
        raise ValueError(f"Incomplete rank {rank}")
    records.extend(rows)
keys = list(records[0])[7:]
print("Projection / mode / min rows / count / median time reduction in percent")
print(*keys)
for projection in ("w1", "w2"):
    for mode, minimum in (("mixed", 1), ("spread", 1), ("typical", 8), ("hot", 10)):
        groups = ("mixed", "spread") if mode == "typical" else (mode,)
        cases = [
            r
            for r in records
            if r["projection"] == projection
            and r["mode"] in groups
            and int(r["rows"]) >= minimum
        ]
        print(
            projection,
            mode,
            minimum,
            len(cases),
            *[
                round(
                    statistics.median(
                        100 * (1 - float(r[k]) / float(r["stock"])) for r in cases
                    ),
                    2,
                )
                for k in keys
            ],
        )

"""GPU comparison on one idle Spark. Keep rank and local manifest in sync."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experimental.w2.probe import Driver, bench, guard, weights

variants = ["cache8", "stream8", "unique8", "cache16", "stream16", "unique16"]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("stock", type=Path)
p.add_argument("candidate", type=Path)
p.add_argument("rank", type=int, choices=(0, 1))
opt = p.parse_args()
guard(6400)
gpu = Driver(opt.stock, opt.candidate)
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(
    ["projection", "rank", "rows", "mode", "tiles", "routes", "stock", *variants]
)
for proj in ["w1", "w2"]:
    buffers = weights(gpu, opt.root, opt.rank, proj == "w1")

    class Sink:
        def writerow(self, row, name=proj):
            writer.writerow([name, *row])

    for rows in [1, 3, 4, 8, 10, 12, 16, 24]:
        for mode in ["mixed", "spread", "hot"] if rows > 1 else ["mixed", "empty"]:
            bench(
                gpu,
                *buffers[:2],
                rows,
                mode,
                Sink(),
                opt.rank,
                su=buffers[2] if len(buffers) > 2 else None,
                variants=variants,
                prefix="traffic_" + proj + "_",
            )
    for ptr in buffers:
        gpu.call("cuMemFree_v2", ptr)

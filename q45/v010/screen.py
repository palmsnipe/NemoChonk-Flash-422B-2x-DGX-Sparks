"""Offline per-rank screening probe. Requires the runtime cubin and a stopped pair."""
import argparse
import json
from pathlib import Path
import subprocess


def output_shard(root, rank):
    path = root / "manifests" / f"native{rank}" / "manifest.json"
    mapping = json.loads(path.read_text())["weight_map"]
    name = mapping["output.trellis"]
    if name != mapping["output.svh"]:
        raise ValueError("Expected both tensors in the same file")
    with open(name, "rb") as f:
        count = int.from_bytes(f.read(8), "little")
        if not 0 < count < 100_000_000:
            raise ValueError("Invalid tensor header")
        header = json.loads(f.read(count))
    offsets = []
    for key, shape, dtype in (("output.trellis", [352, 16384, 96], "I16"), ("output.svh", [262144], "F16")):
        entry = header[key]
        if entry["shape"] != shape or entry["dtype"] != dtype:
            raise ValueError(f"Unexpected geometry for {key}")
        offsets.append(str(8 + count + entry["data_offsets"][0]))
    return name, offsets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rank", choices=("0", "1"))
    args = parser.parse_args()
    name, offsets = output_shard(args.root, args.rank)
    lines = Path("/proc/meminfo").read_text().splitlines()
    available = next((int(line.split()[1]) for line in lines if line.startswith("MemAvailable:")), 0)
    if available < 117 * 1024 * 1024:
        raise SystemExit("Run only on an idle node with 117 GiB available")
    subprocess.run(["build/screen", args.rank, name, *offsets, "runtime/AllOpt.cubin"], check=True)

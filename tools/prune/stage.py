"""Verify the four-layer overlay and redirect only the corresponding expert keys."""

import argparse
import json
import math
import re
import struct
from pathlib import Path

from geometry import WIDTHS


def tensors(layer, first):
    for expert in range(first, first + 16):
        width = WIDTHS[layer]
        for proj, k, n in [("w1", 1536, width), ("w2", width, 1536)]:
            key = f"layers.{layer}.experts.{expert}.{proj}."
            yield key + "suh", "F16", [k]
            yield key + "svh", "F16", [n]
            yield key + "trellis", "I16", [k // 16, n // 16, 48]
            yield key + "mul1", "I32", []


def verify(path, layer, first):
    with path.open("rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        if not 0 < size < 2**20:
            raise ValueError(f"Bad header size in {path}")
        header = json.loads(f.read(size))
        spans = []
        for name, dtype, shape in tensors(layer, first):
            meta = header.pop(name)
            lo, hi = meta["data_offsets"]
            if (
                meta["dtype"] != dtype
                or meta["shape"] != shape
                or hi - lo != math.prod(shape) * (4 if dtype == "I32" else 2)
            ):
                raise ValueError(f"Bad type, shape or byte count for {name}")
            if dtype == "I32":
                f.seek(8 + size + lo)
                if f.read(4) != struct.pack("<I", 0x83DCD12D):
                    raise ValueError(f"Unexpected codebook for {name}")
            spans.append((lo, hi))
        end = 0
        for lo, hi in sorted(spans):
            if lo != end:
                raise ValueError(f"Bad tensor offsets in {path}")
            end = hi
        if header or 8 + size + end != path.stat().st_size:
            raise ValueError(f"Unexpected tensors or file size in {path}")
    rows = json.loads(path.with_suffix(".json").read_text())
    if [(r["layer"], r["expert"]) for r in rows] != [
        (layer, i) for i in range(first, first + 16)
    ]:
        raise ValueError(f"Incomplete statistics for {path}")
    for r in rows:
        if (
            not all(math.isfinite(x) for x in r.values())
            or not 0 <= r["w1"] < 0.06
            or not 0 <= r["w2"] < 0.06
        ):
            raise ValueError(r)
    if not 0 <= rows[0]["prune_only"] < 1e-5:
        raise ValueError(rows[0])
    return rows


def stage(root):
    outputs = {}
    for rank in (0, 1):
        path = root / f"rank{rank}-native-mtp.json"
        data = json.loads(path.read_text())
        if (
            data["rank"] != rank
            or data["revision"] != "049e2ade35e2faf982ccf68a7064fb4fa31823e9"
        ):
            raise ValueError(f"Wrong rank or base checkpoint in {path}")
        wm = data["weight_map"]
        selected = {
            key
            for key in wm
            if (m := re.match(r"layers\.(\d+)\.experts\.", key)) and int(m[1]) in WIDTHS
        }
        for layer in WIDTHS:
            for first in range(256 * rank, 256 * (rank + 1), 16):
                name = f"pruned-{layer}-{first}.safetensors"
                verify(root / "pruned" / name, layer, first)
                for key, _, _ in tensors(layer, first):
                    selected.remove(key)
                    wm[key] = "/runtime/pruned/" + name
        if selected:
            raise ValueError(f"Unmapped tensors in {path}")
        outputs[path] = json.dumps(data, separators=(",", ":")) + "\n"
    for path, text in outputs.items():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(path)
        print(f"{path} mapped 8192 expert tensors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, default=Path("runtime"), nargs="?")
    stage(parser.parse_args().root)

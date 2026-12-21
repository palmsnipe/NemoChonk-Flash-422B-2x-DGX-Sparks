"""CPU-only positive and negative overlay checks with sparse scratch files."""

import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from geometry import WIDTHS
from stage import tensors, verify


class Overlay(unittest.TestCase):
    def test_geometry(self):
        patch = (
            Path(__file__).resolve().parents[2]
            / "patches/p25/0022-pruned-four-layer.patch"
        ).read_text()
        for layer, width in WIDTHS.items():
            self.assertIn(f"+        {layer} => {width},", patch)
            self.assertEqual(width % 256, 0)
            self.assertLess(width, 7168)

    def test_validate(self):
        layer = 16
        header = {}
        size = 0
        for key, dtype, shape in tensors(layer, 0):
            end = size + math.prod(shape) * (4 if dtype == "I32" else 2)
            header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [size, end]}
            size = end
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.safetensors"
            rows = [
                {"layer": layer, "expert": i, "w1": 0.02, "w2": 0.01, "prune_only": 0}
                for i in range(16)
            ]
            path.with_suffix(".json").write_text(json.dumps(rows))
            raw = json.dumps(header).encode()
            with path.open("wb") as f:
                f.write(struct.pack("<Q", len(raw)))
                f.write(raw)
                for meta in header.values():
                    if meta["dtype"] == "I32":
                        f.seek(8 + len(raw) + meta["data_offsets"][0])
                        f.write(struct.pack("<I", 0x83DCD12D))
            self.assertEqual(verify(path, layer, 0), rows)
            with path.open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                verify(path, layer, 0)
            with path.open("rb+") as f:
                f.truncate(8 + len(raw) + size)
                f.seek(-4, 2)
                f.write(bytes(4))
            with self.assertRaises(ValueError):
                verify(path, layer, 0)


if __name__ == "__main__":
    unittest.main()

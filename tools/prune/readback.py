"""Reopen every shard, decode one pair per shard and check it against conversion data."""

import argparse
import json
import time
from pathlib import Path

import torch
from codec import Codec
from convert import BASE, SOURCE, dequant, mx, nmse
from geometry import WIDTHS
from safetensors import safe_open
from stage import verify


def check(rank, wait):
    torch.backends.cuda.matmul.allow_tf32 = False
    codec = Codec()
    clamp = json.loads((BASE / "params.json").read_text())[
        "squared_relu_tanh_clamp_scale"
    ]
    index = json.loads((SOURCE / "consolidated.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for layer in WIDTHS:
        for first in range(rank * 256, (rank + 1) * 256, 16):
            path = Path(f"rank{rank}/pruned-{layer}-{first}.safetensors")
            deadline = time.monotonic() + wait
            while not path.is_file() and time.monotonic() < deadline:
                time.sleep(2)
            row = verify(path, layer, first)[0]
            key = f"layers.{layer}.experts.{first}."
            with safe_open(SOURCE / index[key + "w1.weight"], framework="pt") as src:
                w1, _ = mx(src, key + "w1")
                w2, _ = mx(src, key + "w2")
            with safe_open(path, framework="pt") as dest:
                a, b = (dequant(codec, dest, key + proj) for proj in ("w1", "w2"))
            gen = torch.Generator(device="cuda").manual_seed(
                765400 + layer * 512 + first
            )
            x = torch.randn(64, 1536, device="cuda", generator=gen)

            def run(u, v, x=x):
                return (torch.tanh((x @ u.T) / clamp).relu() * clamp).square() @ v.T

            error = nmse(run(w1, w2), run(a, b))
            if not abs(error - row["trial"]) < 1e-7:
                raise ValueError((path, error, row["trial"]))
            print(path.name, error, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("rank", type=int, choices=[0, 1])
    parser.add_argument(
        "--wait", type=int, default=0, help="seconds to wait for each next shard"
    )
    args = parser.parse_args()
    check(args.rank, args.wait)

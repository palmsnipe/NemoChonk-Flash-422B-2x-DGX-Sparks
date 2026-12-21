"""Convert rank-local subsets of four early experts from native MXFP4 to EXL3 K3."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from codec import Codec
from geometry import WIDTHS
from safetensors import safe_open
from safetensors.torch import save_file
from stage import verify

SOURCE = Path(
    "/hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/bc99044e7a0f40f04f349437a65aa4d4677124fc"
)
BASE = Path(
    "/hub/models--Mia-AiLab--NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw/snapshots/049e2ade35e2faf982ccf68a7064fb4fa31823e9"
)


def mx(f, key):
    b = f.get_tensor(key + ".weight").cuda()
    e = f.get_tensor(key + ".weight_scale").cuda()
    v = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
    )
    x = torch.stack([v[(b & 15).long()], v[(b >> 4).long()]], -1)
    return (
        x.reshape(*e.shape, 32) * torch.exp2(e.float() - 127).unsqueeze(-1)
    ).flatten(1), e


def dequant(c, f, key):
    a = f.get_tensor(key + ".suh").cuda().float()
    b = f.get_tensor(key + ".svh").cuda().float()
    t = f.get_tensor(key + ".trellis").cuda()
    return (c.restore(c.unpack(t), len(a), len(b)) * a[:, None] * b[None, :]).T


def nmse(x, y):
    return float((x - y).square().sum() / x.square().sum().clamp_min(1e-20))


def quant(c, w, key):
    x = w.T.contiguous()
    k, n = x.shape

    def sign(n):
        return torch.randint(2, (n,), device="cuda").float() * 2 - 1

    v = x.square().mean(0).sqrt()
    v = v / v.mean().clamp_min(1e-12) * sign(n)
    y = x / torch.where(v == 0, 1.0, v)
    u = y.square().mean(1).sqrt() / 1.21 * sign(k)
    y = y / torch.where(u == 0, 1.0, u)[:, None]
    y = c.had(c.had(y).T).T
    tiles = (
        y.reshape(k // 16, 16, n // 16, 16)
        .transpose(1, 2)
        .reshape(-1, 256)[:, c.perm]
        .contiguous()
    )
    p, q = c.encode(tiles)
    z = c.restore(q, k, n)
    # Fit diagonal input/output factors with fixed trellises. Never amplify zero rows.
    for _ in range(2):
        zv = z * v
        u = (zv * x).sum(1) / zv.square().sum(1).clamp_min(1e-20)
        zu = z * u[:, None]
        v = (zu * x).sum(0) / zu.square().sum(0).clamp_min(1e-20)
    u, v = u.half(), v.half()
    rec = (z * u[:, None] * v[None, :]).T
    err = nmse(w, rec)
    if not 0 <= err < 0.06:
        raise ValueError((key, err))
    return (
        {
            key + ".trellis": p.view(k // 16, n // 16, 48).cpu(),
            key + ".suh": u.cpu(),
            key + ".svh": v.cpu(),
            key + ".mul1": torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32),
        },
        rec,
        err,
    )


def convert(c, l, i, native, base, check, clamp):
    torch.manual_seed(100000 + l * 512 + i)
    name = f"layers.{l}.experts.{i}."
    w1, e = mx(native, name + "w1")
    w2, _ = mx(native, name + "w2")
    if not w1.shape == w2.T.shape == (7168, 1536):
        raise ValueError((name, w1.shape, w2.shape))
    dead = e.max(1).values < 112
    score = w1.square().sum(1).square() * w2.square().sum(0)
    # The width is a multiple of 256. Only below-threshold channels may
    # be omitted. Any remaining inactive channels become exact zero padding.
    count = 7168 - WIDTHS[l]
    if int(dead.sum()) < count:
        raise ValueError((name, "too few below threshold"))
    drop = score.masked_fill(~dead, torch.inf).argsort(stable=True)[:count]
    keep = torch.ones(7168, dtype=torch.bool, device="cuda")
    keep[drop] = False
    # Spread active channels evenly over 128-way Hadamard groups.
    idx = keep.nonzero().flatten()
    idx = idx[dead[idx].int().argsort(stable=True)].view(128, -1).T.flatten()
    x, y = w1[idx], w2[:, idx]
    x[dead[idx]] = 0
    y[:, dead[idx]] = 0
    a, qa, err1 = quant(c, x, name + "w1")
    b, qb, err2 = quant(c, y, name + "w2")
    stats = {
        "layer": l,
        "expert": i,
        "w1": err1,
        "w2": err2,
        "removed_score": float(score[drop].sum() / score.sum()),
    }
    if check:
        orig1, orig2 = [dequant(c, base, name + w) for w in ("w1", "w2")]
        stats.update(mia1=nmse(w1, orig1), mia2=nmse(w2, orig2))
        gen = torch.Generator(device="cuda").manual_seed(765400 + l * 512 + i)
        inp = torch.randn(64, 1536, device="cuda", generator=gen)

        def expert(a, b):
            h = inp @ a.T
            return (torch.tanh(h / clamp).relu() * clamp).square() @ b.T

        ref = expert(w1, w2)
        stats.update(
            prune_only=nmse(ref, expert(x, y)),
            mia=nmse(ref, expert(orig1, orig2)),
            trial=nmse(ref, expert(qa, qb)),
        )
        if not (
            stats["mia1"] < 0.15 and stats["mia2"] < 0.15 and stats["prune_only"] < 1e-5
        ):
            raise ValueError(stats)
    return a | b, stats


def run(rank, pilot, resume):
    clamp = json.loads((BASE / "params.json").read_text())[
        "squared_relu_tanh_clamp_scale"
    ]
    print("clamp", clamp)
    torch.backends.cuda.matmul.allow_tf32 = False
    c = Codec()
    index = json.loads((SOURCE / "consolidated.safetensors.index.json").read_text())[
        "weight_map"
    ]
    old = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
    out = Path(f"rank{rank}")
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    for l in WIDTHS:
        for first in range(rank * 256, rank * 256 + (1 if pilot else 256), 16):
            dest = out / f"pruned-{l}-{first}.safetensors"
            if not pilot and dest.exists():
                if not resume:
                    raise FileExistsError(dest)
                verify(dest, l, first)
                print("validated existing shard", dest)
                continue
            weights = {}
            records = []
            for i in range(first, first + (1 if pilot else 16)):
                key = f"layers.{l}.experts.{i}.w1."
                with (
                    safe_open(SOURCE / index[key + "weight"], framework="pt") as f,
                    safe_open(BASE / old[key + "trellis"], framework="pt") as b,
                ):
                    part, stat = convert(c, l, i, f, b, i % 16 == 0, clamp)
                weights.update(part)
                records.append(stat)
                if i == first:
                    print(stat, flush=True)
            if not pilot:
                tmp = dest.with_suffix(".part")
                save_file(weights, tmp)
                dest.with_suffix(".json").write_text(
                    json.dumps(records, allow_nan=False)
                )
                os.replace(tmp, dest)
            print("finished", dest, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rank", type=int, choices=[0, 1])
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="validate and skip completed shards in this conversion",
    )
    args = ap.parse_args()
    run(args.rank, args.pilot, args.resume)

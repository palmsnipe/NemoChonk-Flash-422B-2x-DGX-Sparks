"""Compare narrow CUDA results to frozen kernels with inactive channels zero-padded."""

import argparse
import ctypes as ct

import torch
from geometry import WIDTHS
from torch.nn.functional import pad

cuda = ct.CDLL("libcuda.so.1")
ptr = ct.c_void_p


def checked(err):
    if err:
        raise RuntimeError(f"CUDA driver status {err}")


class Module:
    def __init__(self, path):
        self.handle = ptr()
        checked(cuda.cuModuleLoad(ct.byref(self.handle), path.encode()))

    def run(self, name, grid, block, *args):
        fn = ptr()
        checked(cuda.cuModuleGetFunction(ct.byref(fn), self.handle, name.encode()))
        params = [
            ptr(v.data_ptr())
            if isinstance(v, torch.Tensor)
            else ct.c_float(v)
            if isinstance(v, float)
            else ct.c_int(v)
            for v in args
        ]
        raw = (ptr * len(args))(*(ct.addressof(p) for p in params))
        checked(
            cuda.cuLaunchKernel(
                fn,
                *grid,
                block,
                1,
                1,
                0,
                ptr(torch.cuda.current_stream().cuda_stream),
                raw,
                None,
            )
        )
        torch.cuda.synchronize()


def check(ref, trial, width, mode):
    # Two experts, including a short final tile. Exercise nonzero expert strides.
    counts = [7, 3] if mode == "decode" else [64, 13]
    rows = sum(counts)

    def i32(x):
        return torch.tensor(x, dtype=torch.int32)

    tiles = [i32([1, 0]), i32([0, counts[0]]), i32(counts), i32([2])]
    tok = torch.arange(rows, dtype=torch.int32)
    slot = torch.zeros_like(tok)
    weights = torch.rand(rows)
    w1 = torch.randint(-32768, 32768, (2, 96, width // 16, 48), dtype=torch.int16)
    w2 = torch.randint(-32768, 32768, (2, width // 16, 96, 48), dtype=torch.int16)
    v1 = torch.randn(2, width).half() * 0.04
    u2 = torch.randn(2, width).half() * 0.3
    v2 = torch.randn(2, 1536).half() * 0.04
    x = torch.randn(rows, 1536).half()
    fp8 = x.to(torch.float8_e4m3fn).view(torch.uint8)
    scales = torch.full((rows, 12), 0x7F7F7F7F, dtype=torch.int32)
    out = []
    for mod, n in [(ref, 7168), (trial, width)]:
        extra = n - width
        a = pad(w1, (0, 0, 0, extra // 16))
        b = pad(w2, (0, 0, 0, 0, 0, extra // 16))
        sv = pad(v1, (0, extra))
        su = pad(u2, (0, extra))
        if mode == "decode":
            h = torch.zeros(rows, n, dtype=torch.float16)
            y = torch.zeros(rows, 4, 1536)
            mod.run(
                "tf_ml5_exl3_moe_w1_k3_grouped_fused_rot",
                (n // 128, 2, 1),
                128,
                x,
                a,
                sv,
                su,
                tok,
                slot,
                *tiles,
                h,
                1,
                n,
                1536,
                16.0,
                1 / 16,
            )
            mod.run(
                "tf_ml5_exl3_moe_w2_k3_grouped_sk2",
                (12, 4, 2),
                128,
                h,
                b,
                v2,
                tok,
                slot,
                *tiles,
                weights,
                y,
                1,
                1536,
                n,
            )
            y = y.sum(1)
        else:
            suffix = "_prune4" if mod is trial else ""
            h = torch.zeros(rows, n, dtype=torch.uint8)
            sf = torch.zeros(rows, n // 128, dtype=torch.int32)
            y = torch.zeros(rows, 1536)
            mod.run(
                "tf_ml5_p25_w1_mxfp8" + suffix,
                (n // 128, 2, 1),
                256,
                fp8,
                scales,
                a,
                sv,
                su,
                *tiles,
                h,
                sf,
                16.0,
                1 / 16,
            )
            if mode == "ordered":
                suffix += "_ordered"
            mod.run(
                "tf_ml5_p25_w2_mxfp8" + suffix,
                (12, 2, 1),
                256,
                h,
                sf,
                b,
                v2,
                tok,
                slot,
                *tiles,
                weights,
                y,
                1,
                *([n] if mod is trial else []),
            )
            h = torch.cat(
                (h[:, :width], sf[:, : width // 128].contiguous().view(torch.uint8)), 1
            )
        out.append((h if mode != "decode" else h[:, :width], y))
    (h0, y0), (h1, y1) = out
    if not torch.equal(h0, h1) or not torch.isfinite(y1).all() or not y0.abs().max():
        raise ValueError((mode, width, "W1 mismatch or invalid W2"))
    err = float(torch.linalg.vector_norm(y1 - y0) / torch.linalg.vector_norm(y0))
    print(mode, width, "W1 exact, W2 relative L2", err)
    # Split-K reduction groups differ when the inner dimension changes.
    if err > (1e-5 if mode == "decode" else 0):
        raise ValueError((mode, width, err))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    args = ap.parse_args()
    torch.set_default_device("cuda")
    torch.manual_seed(16743)
    torch.cuda.init()
    torch.zeros(1)
    ref, trial = Module(args.baseline), Module(args.candidate)
    for width in [7168, *WIDTHS.values()]:
        for mode in ("decode", "ordered", "atomic"):
            check(ref, trial, width, mode)

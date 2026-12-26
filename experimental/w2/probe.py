"""Compare weighted W2 partials and final BF16 on an idle Q45 Spark."""

import argparse
import array
import csv
import ctypes as c
import json
import random
import statistics
import sys
from pathlib import Path

N, K, EXPERTS, SLOTS, SPLITS = 1536, 7168, 48, 10, 4
WEIGHT_BYTES = K * N * 3 // 8
VARIANTS = ["transpose", "shuffle", "compact", "plain5", "plain4", "shuffle4"]


def guard(mib):
    with open("/proc/meminfo") as f:
        available = next(int(r.split()[1]) for r in f if r.startswith("MemAvailable:"))
    if available < mib * 1024:
        raise RuntimeError(f"probe stopped under {mib} MiB available")


def weights(gpu, root, rank, up=False):
    n = K if up else N
    tensors = json.loads((root / f"manifests/native{rank}/manifest.json").read_text())[
        "weight_map"
    ]
    codes = gpu.alloc(EXPERTS * WEIGHT_BYTES)
    sv = gpu.alloc(EXPERTS * n * 2)
    su = gpu.alloc(EXPERTS * n * 2) if up else None
    buf = c.create_string_buffer(WEIGHT_BYTES)
    for i in range(EXPERTS):
        guard(5900)
        prefix = (
            f"layers.7.experts.{256 * rank + i}.w1."
            if up
            else f"layers.7.experts.{256 * rank + i}.w2."
        )
        specs = [
            (
                prefix + "trellis",
                WEIGHT_BYTES,
                "I16",
                [96, 448, 48] if up else [448, 96, 48],
                codes,
            ),
            (prefix + "svh", n * 2, "F16", [n], sv),
        ]
        if up:
            specs.append(
                (f"layers.7.experts.{256 * rank + i}.w2.suh", n * 2, "F16", [n], su)
            )
        for key, size, dtype, shape, addr in specs:
            with open(tensors[key], "rb", buffering=0) as f:
                end = int.from_bytes(f.read(8), "little")
                if not 0 < end < 100_000_000:
                    raise ValueError(end)
                item = json.loads(f.read(end))[key]
                lo, hi = item["data_offsets"]
                if hi - lo != size or item["dtype"] != dtype or item["shape"] != shape:
                    raise ValueError(key)
                f.seek(8 + end + lo)
                if f.readinto(memoryview(buf)[:size]) != size:
                    raise OSError(key)
                gpu.call(
                    "cuMemcpyHtoD_v2", ptr(addr.value + i * size), buf, c.c_size_t(size)
                )
    if up:
        return codes, sv, su
    return codes, sv


ptr = c.c_void_p
num = c.c_int


class Driver:
    def __init__(self, release, candidate):
        self.lib = c.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        self.ctx = self.handle("cuDevicePrimaryCtxRetain", 0)
        self.call("cuCtxSetCurrent", self.ctx)
        self.stock = self.handle("cuModuleLoad", bytes(release))
        self.new = self.handle("cuModuleLoad", bytes(candidate))
        self.stream = self.handle("cuStreamCreate", 0)
        self.start = self.handle("cuEventCreate", 0)
        self.stop = self.handle("cuEventCreate", 0)

    def call(self, name, *args):
        error = getattr(self.lib, name)(*args)
        if error:
            raise RuntimeError(name, error)

    def handle(self, name, *args):
        h = ptr()
        self.call(name, c.byref(h), *args)
        return h

    def alloc(self, size, src=None):
        p = self.handle("cuMemAlloc_v2", c.c_size_t(size))
        if src is not None:
            self.call("cuMemcpyHtoD_v2", p, src, c.c_size_t(size))
        return p

    def download(self, arg, size):
        host = c.create_string_buffer(size)
        self.call("cuMemcpyDtoH_v2", host, arg, c.c_size_t(size))
        return host.raw

    def kernel(self, mod, name, grid, threads, args):
        fun = self.handle("cuModuleGetFunction", mod, name.encode())
        params = (ptr * len(args))(*(c.addressof(x) for x in args))

        def launch():
            # Keep ctypes arguments alive, including the scalar launch geometry.
            if args:
                self.call(
                    "cuLaunchKernel",
                    fun,
                    *grid,
                    threads,
                    1,
                    1,
                    0,
                    self.stream,
                    params,
                    None,
                )

        return launch

    def time(self, fn, count):
        self.call("cuEventRecord", self.start, self.stream)
        for _ in range(count):
            fn()
        self.call("cuEventRecord", self.stop, self.stream)
        self.call("cuEventSynchronize", self.stop)
        ms = c.c_float()
        self.call("cuEventElapsedTime", c.byref(ms), self.start, self.stop)
        return ms.value * 1000 / count


def bench(
    gpu,
    codes,
    sv,
    rows,
    mode,
    writer,
    rank,
    *,
    su=None,
    variants=VARIANTS,
    prefix="q45_w2_",
):
    up = su is not None
    n, k = (K, N) if up else (N, K)
    guard(5900)
    rng = random.Random(101 + rows * 10 + rank)
    allocs = []

    def alloc(n, src=None):
        p = gpu.alloc(n, src)
        allocs.append(p)
        return p

    def ints(nums):
        buf = array.array("i", nums).tobytes()
        return alloc(len(buf), buf)

    ids = [-1] * (rows * SLOTS)
    groups = {}
    for tok in range(rows):
        if mode == "empty":
            continue
        if mode == "hot":
            routes = list(range(10))
        elif mode == "mixed":
            routes = rng.sample(range(EXPERTS), rng.randrange(2, 9))
        else:
            routes = [(tok * 5 + i) % EXPERTS for i in range(5)]
        for sl, e in zip(rng.sample(range(SLOTS), len(routes)), routes):
            ids[tok * SLOTS + sl] = e
            groups.setdefault(e, []).append((tok, sl))
    sorted_pairs = []
    starts = []
    counts = []
    for g in groups.values():
        starts.append(len(sorted_pairs))
        counts.append(len(g))
        sorted_pairs.extend(g)
    tiles = len(groups)
    words = rows * SLOTS * k
    sample = array.array(
        "H",
        (
            rng.randrange(0x2100, 0x3700) | (rng.getrandbits(1) << 15)
            for _ in range(32768)
        ),
    )
    x = alloc(2 * words, (sample * ((words + 32767) // 32768))[:words].tobytes())
    wt = array.array("f", (rng.uniform(0.01, 0.19) for _ in ids))
    parts = rows * SLOTS * N * SPLITS
    # Extra 128 canary values after the last token. Poison all masked routes.
    z = alloc(4 * (parts + 128))
    y = alloc(2 * (rows * N + 128))
    args = [
        x,
        codes,
        sv,
        ints([r[0] for r in sorted_pairs] or [0]),
        ints([r[1] for r in sorted_pairs] or [0]),
        ints(list(groups) or [0]),
        ints(starts or [0]),
        ints(counts or [0]),
        ints([tiles]),
        alloc(len(wt) * 4, wt.tobytes()),
        z,
        num(SLOTS),
        num(N),
        num(K),
    ]
    if up:
        grid = (n // 128, rows * SLOTS, 1)
        size = 2 * (rows * SLOTS * n + 128)
        front = alloc(size)
        args = (
            args[:3]
            + [su]
            + args[3:9]
            + [front, num(SLOTS), num(n), num(k), c.c_float(16), c.c_float(1 / 16)]
        )
        stock = gpu.kernel(
            gpu.stock, "tf_ml5_exl3_moe_w1_k3_grouped_fused_rot", grid, 128, args
        )
        kernels = [stock] + [
            gpu.kernel(gpu.new, prefix + name, grid, 128, args) for name in variants
        ]

        def check(i, initial):
            if initial:
                gpu.call("cuMemsetD16_v2", front, 0xFFFF, size // 2)
                gpu.call("cuCtxSynchronize")
                kernels[i]()
            gpu.call("cuStreamSynchronize", gpu.stream)
            out = gpu.download(front, size)
            if out[-256:] != b"\xff" * 256:
                raise ValueError("W1 overrun")
            for j, e in enumerate(ids):
                segment = out[2 * j * n : 2 * (j + 1) * n]
                if e < 0 and segment != b"\xff" * (2 * n):
                    raise ValueError("masked W1 write")
                if e >= 0 and segment[:2] == b"\xff\xff":
                    raise ValueError("missing W1 row")
            return out, b""
    else:
        grid = (N // 128, SPLITS, rows * SLOTS)
        stock = gpu.kernel(
            gpu.stock, "tf_ml5_exl3_moe_w2_k3_grouped_sk2", grid, 128, args
        )
        kernels = [stock] + [
            gpu.kernel(gpu.new, prefix + name, grid, 128, args) for name in variants
        ]
        reduce = gpu.kernel(
            gpu.stock,
            "tf_ml5_moe_reduce_slots_f32_to_bf16",
            (N // 256, rows, 1),
            256,
            [z, ints(ids), y, num(rows), num(SLOTS), num(N), num(SPLITS)],
        )

        def check(i, initial):
            if initial:
                gpu.call("cuMemsetD32_v2", z, 0xFFFFFFFF, parts + 128)
                gpu.call("cuMemsetD16_v2", y, 0xFFFF, rows * N + 128)
                gpu.call("cuCtxSynchronize")
                kernels[i]()
            reduce()
            gpu.call("cuStreamSynchronize", gpu.stream)
            out = gpu.download(y, 2 * (rows * N + 128))
            if out[-256:] != b"\xff" * 256 or any(
                v & 0x7F80 == 0x7F80 for v in memoryview(out)[:-256].cast("H")
            ):
                raise RuntimeError("invalid BF16 result", rows, mode, i)
            return gpu.download(z, 4 * (parts + 128)), out

    ref = check(0, True)
    if not up and ref[0][-512:] != b"\xff" * 512:
        raise ValueError("reference overrun")
    for i in range(1, len(kernels)):
        got = check(i, True)
        if ref != got:
            raise ValueError(
                "bit mismatch",
                rows,
                mode,
                variants[i - 1],
                ref[0] == got[0],
                ref[1] == got[1],
            )
    samples = [[] for _ in kernels]
    count = 12 if tiles > 16 else 30
    for fn in kernels:
        gpu.time(fn, 4)
    for rep in range(9):
        for j in range(len(kernels)):
            i = (rep + j) % len(kernels)
            samples[i].append(gpu.time(kernels[i], count))
        guard(5900)
    for i in range(len(kernels)):
        gpu.time(kernels[i], 4)
        if check(i, False) != ref:
            raise ValueError("repeat mismatch", rows, mode, i)
    writer.writerow(
        [
            rank,
            rows,
            mode,
            tiles,
            len(sorted_pairs),
            *(round(statistics.median(s), 3) for s in samples),
        ]
    )
    sys.stdout.flush()
    for p in allocs:
        gpu.call("cuMemFree_v2", p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("rank", type=int, choices=[0, 1])
    opt = parser.parse_args()
    guard(6400)
    gpu = Driver(opt.stock, opt.candidate)
    codes, sv = weights(gpu, opt.root, opt.rank)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["rank", "rows", "mode", "tiles", "routes", "stock", *VARIANTS])
    for rows in [1, 3, 4, 8, 10, 12, 16, 24]:
        for mode in ["mixed", "spread", "hot"] if rows > 1 else ["mixed", "empty"]:
            bench(gpu, codes, sv, rows, mode, writer, opt.rank)

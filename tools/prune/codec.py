"""K3 mul1 block quantization, including a reference P25-compatible decoder."""

import ctypes
import math
from pathlib import Path

import torch


class Codec:
    def __init__(self):
        self.fn = ctypes.CDLL(str(Path(__file__).with_name("k3.so"))).encode
        self.fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_void_p]
        self.hist = torch.empty(96 * 256 * 8192, dtype=torch.uint8, device="cuda")
        self.states = torch.empty(96 * 256, dtype=torch.int16, device="cuda")
        self.perm = torch.tensor(
            [
                ((i // 8 % 4) * 2 + (i % 2) + ((i >> 1) & 1) * 8) * 16
                + i // 32
                + ((i >> 2) & 1) * 8
                for i in range(256)
            ],
            device="cuda",
        )
        self.inv = self.perm.argsort()
        x = (torch.arange(65536, device="cuda") * 0x83DCD12D) & 0xFFFFFFFF
        h = (
            torch.tensor([0x1EEE, 0xC931 - 65536], device="cuda", dtype=torch.int16)
            .view(torch.float16)
            .float()
        )
        self.table = (
            (
                (1024 + sum((x >> s) & 255 for s in range(0, 32, 8))).float() * h[0]
                + h[1]
            )
            .half()
            .float()
        )
        i = torch.arange(256, device="cuda")
        self.shift = (i * 3 - 13) % 768
        a = torch.ones(1, 1, device="cuda")
        for _ in range(7):
            a = torch.cat([torch.cat([a, a], 1), torch.cat([a, -a], 1)])
        self.h = a / math.sqrt(128)

    def had(self, x):
        return (x.reshape(-1, 128) @ self.h).reshape(x.shape)

    def encode(self, tiles):
        if not (
            tiles.dtype == torch.float32
            and tiles.is_cuda
            and tiles.is_contiguous()
            and tiles.ndim == 2
            and tiles.shape[1] == 256
            and tiles.device == self.hist.device
        ):
            raise ValueError("Expected contiguous CUDA float32 tiles shaped [n, 256]")
        n = tiles.numel() // 256
        assert n * 256 == tiles.numel()
        q = torch.empty_like(tiles)
        packed = torch.empty((n, 48), dtype=torch.int16, device="cuda")
        err = self.fn(
            *(x.data_ptr() for x in (tiles, q, packed, self.states, self.hist)),
            n,
            torch.cuda.current_stream().cuda_stream,
        )
        if err:
            raise RuntimeError(f"CUDA encode failed with code {err}")
        return packed, q

    def unpack(self, packed):
        p = packed.contiguous().view(torch.int32).reshape(-1, 24)
        j = self.shift // 32
        z = (p[:, j].long() << 32) | (p[:, (j + 1) % 24].long() & 0xFFFFFFFF)
        return self.table[(z >> (48 - self.shift % 32)) & 65535]

    def restore(self, tiles, k, n):
        x = (
            tiles[:, self.inv]
            .reshape(k // 16, n // 16, 16, 16)
            .transpose(1, 2)
            .reshape(k, n)
        )
        return self.had(self.had(x).T).T


if __name__ == "__main__":
    import time

    c = Codec()
    for n in (96, 3072, 16384):
        x = torch.randn(n, 256, device="cuda") * 1.2
        torch.cuda.synchronize()
        t = time.monotonic()
        p, q = c.encode(x)
        torch.cuda.synchronize()
        dt = time.monotonic() - t
        if not torch.equal(c.unpack(p), q):
            raise ValueError("EXL3 pack/unpack mismatch")
        print(
            n,
            dt,
            "M/s",
            x.numel() / dt / 1e6,
            "nmse",
            float((x - q).square().mean() / x.square().mean()),
            "unpack max",
            float((c.unpack(p) - q).abs().max()),
        )

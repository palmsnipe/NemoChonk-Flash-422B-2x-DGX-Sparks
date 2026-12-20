"""Compare P25 K5 CUDA modules on one idle GPU. No checkpoint required."""
import argparse
import ctypes as ct
import random
import statistics
import struct

P, I, U, Size = ct.c_void_p, ct.c_int, ct.c_uint64, ct.c_size_t


class Cuda:
    def __init__(self):
        self.lib = ct.CDLL('libcuda.so.1')
        self.call('cuInit', 0)
        self.ctx = P()
        self.call('cuDevicePrimaryCtxRetain', ct.byref(self.ctx), 0)
        self.call('cuCtxSetCurrent', self.ctx)
        self.start, self.end = P(), P()
        for ev in (self.start, self.end):
            self.call('cuEventCreate', ct.byref(ev), 0)
        self.memory = []

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f'{name} failed with CUDA status {rc}')

    def module(self, path):
        mod = P()
        self.call('cuModuleLoad', ct.byref(mod), path.encode())
        return mod

    def allocate(self, n, data=None):
        p = U()
        self.call('cuMemAlloc_v2', ct.byref(p), Size(n))
        self.memory.append(p)
        if data is not None:
            if len(data) != n:
                raise ValueError('wrong buffer size')
            self.call('cuMemcpyHtoD_v2', p, data, Size(n))
        else:
            self.fill(p, n, 0)
        return p

    def fill(self, p, n, val):
        self.call('cuMemsetD8_v2', p, val, Size(n))

    def read(self, p, n):
        buf = ct.create_string_buffer(n)
        self.call('cuMemcpyDtoH_v2', buf, p, Size(n))
        return buf.raw

    def clear(self):
        while self.memory:
            self.call('cuMemFree_v2', self.memory.pop())

    def kernel(self, module, name, grid, threads, *args):
        k = P()
        # Module pairs may have different K5 block sizes. The symbol
        # suffix is part of the ABI, so a stale launcher fails lookup.
        block_size = 0
        if name == 'tf_ml5_exl3_linear_sk_k5':
            block_size = 256
        elif name == 'tf_ml5_exl3_linear_sk16_k5' and grid[0] * grid[1] <= 48:
            block_size = 512
        legacy = True
        if block_size:
            symbol = f'{name}_t{block_size}'.encode()
            rc = self.lib.cuModuleGetFunction(ct.byref(k), module, symbol)
            if rc == 0:
                threads = block_size
                legacy = False
            elif rc != 500:  # CUDA_ERROR_NOT_FOUND indicates a legacy module
                raise RuntimeError(f'Lookup of {symbol!r} failed with CUDA status {rc}')
        if legacy:
            self.call('cuModuleGetFunction', ct.byref(k), module, name.encode())
        addresses = (P * len(args))(*map(ct.addressof, args))
        def run():
            # The scalar arguments must outlive their address array.
            if args:
                self.call('cuLaunchKernel', k, *grid, 1, threads, 1, 1, 0, None, addresses, None)
        return run

    def time(self, run, repeats):
        self.call('cuEventRecord', self.start, None)
        for _ in range(repeats):
            run()
        self.call('cuEventRecord', self.end, None)
        self.call('cuEventSynchronize', self.end)
        elapsed = ct.c_float()
        self.call('cuEventElapsedTime', ct.byref(elapsed), self.start, self.end)
        return elapsed.value * 1000 / repeats


def compare(gpu, modules, m, n, k, offset):
    rng = random.Random(m * 1000000 + n * 100 + k)
    size = (n + offset) * k * 5 // 8
    w = gpu.allocate(size, rng.randbytes(size))
    sk = 8 if n <= 512 else 4 if n <= 3072 else 2 if n <= 6144 else 1
    stride = n + 128
    out = m * stride * 2 if m else n * k
    y = gpu.allocate(out + 64)
    if m:
        def f16(count):
            raw = b''.join(struct.pack('<e', rng.uniform(-1, 1)) for _ in range(count))
            return gpu.allocate(len(raw), raw)
        x, sv = f16(m * k), f16(n)
        tmp = gpu.allocate(m * sk * n * 4)
        ctr = gpu.allocate(n // 32)
        name = 'tf_ml5_exl3_linear_sk' + ('16' if m > 8 else '') + '_k5'
        grid = (n // 128, sk)
        params = (x, w, sv, y, tmp, ctr, I(m), I(n), I(k), I(stride), I(sk))
    else:
        name = 'tf_ml5_exl3_dequant_k5_to_fp8'
        grid = (k // 16, (n + 63) // 64)
        params = (w, y, I(offset), I(n), I(n + offset), I(k))
    runs = [gpu.kernel(mod, name, grid, 128, *params)
            for mod in modules]
    outputs = []
    for i, run in enumerate(runs):
        gpu.fill(y, out + 64, 0x55)
        if m:
            for row in range(m):
                gpu.fill(U(y.value + row*stride*2), n*2, i)
        else:
            gpu.fill(y, out, i)
        for _ in range(3):
            run()
        outputs.append(gpu.read(y, out+64))
        if outputs[-1][-64:] != b'\x55'*64 or (m and any(gpu.read(ctr, n//32))):
            raise ValueError('guard or counter mismatch')
        if m and any(outputs[-1][2*(r*stride+n):2*(r+1)*stride] != b'\x55'*256 for r in range(m)):
            raise ValueError('stride padding modified')
    if outputs[0] != outputs[1]:
        raise ValueError(f'output mismatch at {m=} {n=} {k=} {offset=}')
    samples = [[], []]
    for i in range(8):
        for j in (i%2, 1-i%2):
            samples[j].append(gpu.time(runs[j], 32 if m else 10))
    a, b = map(statistics.median, samples)
    print(f'{m},{n},{k},{offset},{a:.3f},{b:.3f},{(1-b/a)*100:.2f}', flush=True)
    gpu.clear()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference')
    parser.add_argument('candidate')
    args = parser.parse_args()
    gpu = Cuda()
    mods = [gpu.module(path) for path in (args.reference, args.candidate)]
    print('rows,outputs,inputs,offset,reference_us,candidate_us,saved_pct')
    # rows=0 denotes the prefill dequantizer. Positive rows check the
    # split-K decode paths, including both sides of the eight-row cutoff.
    shapes = [(256, 5632), (1280, 5632), (2560, 5632), (3840, 5632), (7680, 5632),
              (5632, 1280), (4096, 5632), (5632, 4096), (11264, 5632), (5632, 11264),
              (3584, 5632), (5632, 3584), (1536, 5632), (5632, 1536), (512, 5632)]
    for n, k in shapes:
        for m in (0, 4, 6, 9, 12):
            compare(gpu, mods, m, n, k, 0)
    for m in (1, 2, 3, 5, 7, 8, 10, 11, 13, 14, 15, 16):
        compare(gpu, mods, m, 2560, 5632, 0)
    for n, k in ((16, 80), (48, 128), (128, 128), (512, 5632)):
        compare(gpu, mods, 0, n, k, 128)

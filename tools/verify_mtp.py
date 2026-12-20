"""Compare P25's scalar, batched and parallel rejection kernels on an idle GPU."""
import argparse
import ctypes as ct
from statistics import median
import random
import struct
from array import array

I, U, F, P = ct.c_int, ct.c_uint64, ct.c_float, ct.c_void_p


class Driver:
    def __init__(self, path):
        self.lib = ct.CDLL('libcuda.so.1')
        self.call('cuInit', 0)
        self.ctx = P()
        self.call('cuDevicePrimaryCtxRetain', ct.byref(self.ctx), 0)
        self.call('cuCtxSetCurrent', self.ctx)
        self.module = P()
        self.call('cuModuleLoad', ct.byref(self.module), path.encode())
        self.scalar = self.kernel(b'tf_ml5_mtp_verify_sample')
        self.batch = self.kernel(b'tf_ml5_mtp_verify_sample_batch')
        self.reduce = self.kernel(b'tf_ml5_mtp_row_stats')
        self.prepared = self.kernel(b'tf_ml5_mtp_verify_prepared')
        self.start, self.end = P(), P()
        for ev in (self.start, self.end):
            self.call('cuEventCreate', ct.byref(ev), 0)
        self.allocations = []

    def call(self, name, *args):
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f'{name} failed with CUDA status {rc}')

    def kernel(self, name):
        func = P()
        self.call('cuModuleGetFunction', ct.byref(func), self.module, name)
        return func

    def put(self, data):
        buf = data.tobytes()
        ptr = U()
        self.call('cuMemAlloc_v2', ct.byref(ptr), ct.c_size_t(len(buf)))
        self.allocations.append(ptr)
        self.call('cuMemcpyHtoD_v2', ptr, buf, ct.c_size_t(len(buf)))
        return ptr

    def get(self, ptr, count):
        vals = (I * count)()
        self.call('cuMemcpyDtoH_v2', vals, ptr, ct.c_size_t(ct.sizeof(vals)))
        return list(vals)

    def run(self, func, blocks, *params):
        addresses = (P * len(params))(*map(ct.addressof, params))
        self.call('cuLaunchKernel', func, blocks, 1, 1, 256, 1, 1, 0, None, addresses, None)

    def time(self, run, repeats):
        self.call('cuEventRecord', self.start, None)
        for _ in range(repeats):
            run()
        self.call('cuEventRecord', self.end, None)
        self.call('cuEventSynchronize', self.end)
        elapsed = ct.c_float()
        self.call('cuEventElapsedTime', ct.byref(elapsed), self.start, self.end)
        return elapsed.value * 1000 / repeats

    def clear(self):
        while self.allocations:
            self.call('cuMemFree_v2', self.allocations.pop())


def bf16(v):
    return struct.unpack('<I', struct.pack('<f', v))[0] >> 16


def compare(gpu, n, d, vocab, trial, soft=False):
    # Distinct sampler settings and rejection positions within the same wave.
    rng = random.Random((vocab << 16) + n * 128 + d * 16 + trial)
    k = d + 1
    params = [array('f', a[:n]) for a in (
        [.31, .75, 1., 1.2], [.68, .95, 1., .8], [.005, .02, 0., .04])]
    seeds = array('Q', (rng.getrandbits(64) for _ in range(n)))
    q = array('H', [bf16(-40)]) * (n*d*vocab)
    p = array('H', [bf16(-40)]) * (n*k*vocab)
    ids = array('i', [0]) * (d*n)
    expected = []
    for i in range(n):
        stop = (i + trial) % k
        expected.append(stop)
        for j in range(k):
            start = (i*k+j)*vocab
            token = rng.randrange(vocab)
            for t in range(32):
                p[start+(token+t) % vocab] = bf16(rng.uniform(-2, 2))
            if j == d:
                continue
            # A strong draft either matches the target or has zero target mass.
            ids[j*n+i] = token
            if soft:
                # Exercise non-degenerate rejection, top-p, min-p and residual sampling.
                for t in range(32):
                    q[(j*n+i)*vocab+(token+t) % vocab] = bf16(rng.uniform(-1, 1))
                q[(j*n+i)*vocab+token] = bf16(1.5)
                p[start+token] = bf16(rng.uniform(0.5, 3))
                continue
            q[(j*n+i)*vocab+token] = bf16(40)
            if j < stop:
                p[start+token] = bf16(40)
            else:
                p[start+token] = bf16(-40)
    qdev, pdev, idev = map(gpu.put, (q, p, ids))
    samplers = list(map(gpu.put, params))
    sd = gpu.put(seeds)
    outputs = gpu.put(array('i', [-1]) * (n*k))
    counts = gpu.put(array('i', [-1]) * n)
    gpu.run(gpu.batch, n, qdev, pdev, idev, *samplers, sd, outputs, counts, I(n), I(vocab), I(d))
    got, lengths = gpu.get(outputs, n*k), gpu.get(counts, n)
    if any(not 0 <= m <= d for m in lengths) or (not soft and lengths != expected):
        raise RuntimeError(f'accept counts {lengths} vs {expected}')
    rows = n * (2*d+1)
    scratch = gpu.put(array('i', [0]) * (4*rows))
    fast_out = gpu.put(array('i', [-1]) * (n*k))
    fast_counts = gpu.put(array('i', [-1]) * n)
    shape = I(n), I(vocab), I(d)

    def parallel():
        gpu.run(gpu.reduce, rows, qdev, pdev, *samplers, scratch, *shape)
        gpu.run(gpu.prepared, n, qdev, pdev, idev, *samplers, sd, fast_out, fast_counts, *shape, scratch)

    parallel()
    if gpu.get(fast_counts, n) != lengths or gpu.get(fast_out, n*k) != got:
        raise RuntimeError(f'parallel mismatch {n=} {d=} {vocab=} {trial=} {soft=}')
    for i in range(n):
        seq = array('H')
        for j in range(d):
            off = (j*n+i)*vocab
            seq.extend(q[off:off+vocab])
        out = gpu.put(array('i', [-1])*k)
        count = gpu.put(array('i', [-1]))
        gpu.run(gpu.scalar, 1, gpu.put(seq), U(pdev.value+i*k*vocab*2), gpu.put(ids[i::n]),
                *(F(a[i]) for a in params), U(seeds[i]), out, count, I(vocab), I(d))
        m = lengths[i] + 1
        if gpu.get(count, 1)[0] != lengths[i] or gpu.get(out, m) != got[i*k:i*k+m]:
            raise RuntimeError(f'batched mismatch {n=} {d=} {vocab=} {trial=} {i=}')
    if vocab == 262144 and soft and trial == 0:
        def legacy():
            gpu.run(gpu.batch, n, qdev, pdev, idev, *samplers, sd, outputs, counts, *shape)

        timings = [[], []]
        for turn in range(8):
            for j in (turn % 2, 1 - turn % 2):
                timings[j].append(gpu.time((legacy, parallel)[j], 12))
        print(f'{n=} {d=} legacy_us={median(timings[0]):.2f} parallel_us={median(timings[1]):.2f}')
    gpu.clear()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cubin')
    gpu = Driver(parser.parse_args().cubin)
    total = 0
    for size in (1024, 1031, 262144):
        for streams in (1, 2, 3, 4):
            for depth in range(1, 5 if streams == 1 else 4):
                for index in range(depth+1):
                    compare(gpu, streams, depth, size, index)
                    compare(gpu, streams, depth, size, index, soft=True)
                    total += 2*streams
    print(f'{total} scalar/batched/parallel stream comparisons passed')

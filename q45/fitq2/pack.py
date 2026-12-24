"""Pack the pinned Mia FITQ2 checkpoint as rank-local Q45 files without requantization."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time

REPO = 'Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw'
REVISION = '382e7a98a2a53b4e49c1c2e84782aa638bafaaef'
MANIFEST_SHA = '4c1a5e6f28a46fe7932fdcd7563368edea85bd40a2098599cdfac9f1dc2fb0c3'
WORDS = {'fq3p5': 28, 'fq5': 40, 'fq6': 48}
GIB = 1 << 30


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(folder):
    path = folder / 'fitq_manifest.json'
    require(sha(path) == MANIFEST_SHA, 'Wrong manifest revision')
    d = json.loads(path.read_bytes())
    return d['tensors'], d['meta']['shards']


def dimensions(tensors):
    widths = {v['layer']: v['shape'][0] for k, v in tensors.items()
              if k.endswith('.experts.0.gate_up')}
    require(len(widths) == 36 and all(0 < n <= 7168 and n % 128 == 0 for n in widths.values()),
            'Unexpected expert geometry')
    return widths


def partition(name, rec, rank):
    """Return local N, K and the row/column offset in elements."""
    n, k = rec['shape']
    if rec['role'] == 'experts' or rec['role'] == 'indexer' or 'routed_expert_' in name or (
            rec['role'] == 'attn' and name.endswith(('.wk.weight', '.wv.weight'))):
        return n, k, 0, 0
    if name.endswith(('.wo.weight', '.w2.weight')):
        return n, k // 2, 0, rank * (k // 2)
    require(name == 'output.weight' or name.endswith(('.wq.weight', '.wk.weight', '.wv.weight',
            '.wo_gate.weight', '.w1.weight')), name)
    return n // 2, k, rank * (n // 2), 0


def entries(tensors, rank):
    for name, rec in tensors.items():
        role = rec['role']
        if role in ('mtp', 'mtp_experts', 'vision', 'signs'):
            continue
        if rec['kind'] == 'exact':
            size = (4 if rec['dtype'] == 'F32' else 2)
            shape = list(rec['shape'])
            if name == 'tok_embeddings.weight':
                shape[0] //= 2
            for dim in shape:
                size *= dim
            yield name, rec, rec['dtype'], shape, size, 'exact'
            continue
        n, k, _, _ = partition(name, rec, rank)
        words = WORDS[rec['code']]
        size = (n // 16) * (k // 16) * words * 4
        extra = n * 4 + k // 8 + n // 8
        if role == 'experts':
            if int(name.split('.')[3]) // 256 != rank:
                continue
            base = name.rsplit('.', 1)[0] + ('.w1' if name.endswith('gate_up') else '.w2')
            yield base + '.weight', rec, 'U8', [size], size, 'streams'
            yield base + '.weight_scale', rec, 'U8', [extra], extra, 'signs'
        else:
            yield name, rec, 'U8', [size + extra], size + extra, 'linear'


class Source:
    def __init__(self, folder, tensors, shards):
        self.folder, self.tensors, self.shards = folder, tensors, shards
        self.opened = {}

    def verify(self, i):
        if i in self.opened:
            return
        info = self.shards[i]
        path = self.folder / info['file']
        require(path.stat().st_size == info['bytes'] and sha(path) == info['sha256'], path)
        with path.open('rb') as f:
            length, = struct.unpack('<Q', f.read(8))
            require(length + 8 == info['data_offset'], path)
            self.opened[i] = (os.open(path, os.O_RDONLY), json.loads(f.read(length)))
        print('verified', path.name, flush=True)

    def read(self, rec, key, offset=0, size=None):
        i = rec['shard']
        self.verify(i)
        fd, header = self.opened[i]
        start, end = header[rec['parts'][key]]['data_offsets']
        if size is None:
            size = end - start - offset
        require(0 <= offset and 0 <= size <= end - start - offset, key)
        data = os.pread(fd, size, self.shards[i]['data_offset'] + start + offset)
        require(len(data) == size, 'Short read')
        return data

    def chunks(self, entry, rank):
        name, rec, _, _, size, kind = entry
        if kind == 'exact':
            pos = size * rank if name == 'tok_embeddings.weight' else 0
            for i in range(0, size, 8 << 20):
                yield self.read(rec, 'data', pos + i, min(size - i, 8 << 20))
            return
        n, k, row, col = partition(name, rec, rank)
        if kind != 'signs':
            # Preserve input-major 16x16 trellis rings. Split only at FWHT boundaries.
            orig = rec['shape'][0]
            stride = (orig // 16) * WORDS[rec['code']] * 4
            rows = max(1, (8 << 20) // stride)
            for j in range(0, k // 16, rows):
                data = self.read(rec, 'streams', (col // 16 + j) * stride, min(k // 16 - j, rows) * stride)
                if orig == n:
                    yield data
                else:
                    begin, span = stride * row // orig, stride * n // orig
                    yield b''.join(data[i + begin:i + begin + span] for i in range(0, len(data), stride))
        if kind != 'streams':
            yield self.read(rec, 's_row', row * 4, n * 4)
            yield self.read(self.tensors[rec['sign_in']], 'bits', col // 8, k // 8)
            yield self.read(rec, 'out_signs', row // 8, n // 8) if rec['rot_out'] == 128 else bytes(n // 8)


def header(group):
    info = {}
    offset = 0
    for key, _, dtype, shape, size, _ in group:
        require(key not in info, key)
        info[key] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
        offset += size
    raw = json.dumps(info, separators=(',', ':')).encode()
    raw += b' ' * (-(len(raw) + 8) % 64)
    return struct.pack('<Q', len(raw)) + raw


def emit(folder, worker, name, data):
    dest = folder / name
    require(re.fullmatch(r'/[a-zA-Z0-9_./-]+', str(dest)), 'Unsafe path')
    tmp = str(dest) + '.partial'
    # Rank 1 goes directly to the worker so the head never needs a second rank copy.
    if worker:
        proc = subprocess.Popen(['ssh', '-T', '-oBatchMode=yes', worker, f'cat > {tmp}'], stdin=subprocess.PIPE)
        out = proc.stdin
    else:
        out = open(tmp, 'wb')
    digest = hashlib.sha256()
    with out:
        for buf in data:
            digest.update(buf)
            out.write(buf)
    h = digest.hexdigest()
    if worker:
        require(proc.wait() == 0, 'SSH transfer failed')
        subprocess.run(['ssh', '-n', worker, f'echo "{h}  {tmp}" | sha256sum -c - && mv {tmp} {dest}'], check=True)
    else:
        require(sha(Path(tmp)) == h, name)
        os.replace(tmp, dest)
    return h


def payload(src, group, rank):
    yield header(group)
    for entry in group:
        total = 0
        for buf in src.chunks(entry, rank):
            total += len(buf)
            yield buf
        require(total == entry[4], entry[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('base', type=Path, help='Prepared Q45 native0 tokenizer and architecture')
    p.add_argument('--worker')
    p.add_argument('--wait', action='store_true')
    args = p.parse_args()
    tensors, shards = load(args.source)
    require(sha(args.base / 'tekken.json') == '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c', 'Wrong Tekken v15 vocabulary')
    require(sha(args.base / 'params.json') == '388ee92200a5ef1fc823e441b6584c15e2a3e69be9e944ab84766b8bd44299c3', 'Unexpected base architecture')
    params = json.loads((args.base/'params.json').read_text())
    params.pop('mxfp4_pruned_experts', None)
    params['layer_expert_hidden_dims'] = dimensions(tensors)
    src = Source(args.source, tensors, shards)
    work = {}
    for rank in range(2):
        groups = collections.defaultdict(list)
        for x in entries(tensors, rank):
            groups[x[1]['shard']].append(x)
        total = sum(x[4] for g in groups.values() for x in g)
        require(total <= 81*GIB, 'Too large for the Q45 FITQ2 allocation')
        print(f'Rank {rank} packed weights upper bound {total / GIB:.5f} GiB')
        folder = Path.cwd() / 'engine/q45/manifests' / f'native{rank}'
        worker = args.worker if rank else None
        if worker:
            require(re.fullmatch(r'[\w.-]+@[\w.-]+', worker), 'Invalid worker')
            require(re.fullmatch(r'/[a-zA-Z0-9_./-]+', str(folder)), 'Unsafe path')
            subprocess.run(['ssh','-n', worker, f'mkdir -p {folder}'], check=True)
        else:
            folder.mkdir(parents=True, exist_ok=True)
        hashes, mapping = {}, {}
        work[rank] = groups, folder, worker, hashes, mapping
    pending = set(range(len(shards)))
    while pending:
        ready = [i for i in sorted(pending) if (args.source/shards[i]['file']).is_file()]
        if not ready:
            if not args.wait:
                raise FileNotFoundError('Missing shards: ' + str(sorted(pending)))
            time.sleep(12)
            continue
        for i in ready:
            src.verify(i)
            for rank, (groups, folder, worker, hashes, mapping) in work.items():
                group = groups.get(i, [])
                if not group:
                    continue
                if any(not (args.source / shards[tensors[x[1]['sign_in']]['shard']]['file']).exists()
                       for x in group if x[1]['kind'] == 'packed'):
                    break
                name = f'fitq2-{i:02d}.safetensors'
                if name not in hashes:
                    hashes[name] = emit(folder, worker, name, payload(src, group, rank))
                    mapping.update({x[0]:name for x in group})
                    print('packed', rank, name, flush=True)
            else:
                pending.remove(i)
        if len(pending) and all(i in pending for i in ready):
            time.sleep(12)
    for rank, (_, folder, worker, hashes, mapping) in work.items():
        require(len(mapping) == 38220, 'Incomplete TP2 map')
        manifest = dict(schema='q45.fitq2.v1', revision=REVISION, rank=rank, weight_map=mapping)
        for filename, content in [('params.json', json.dumps(params).encode()),
                                  ('tekken.json', (args.base/'tekken.json').read_bytes()),
                                  ('manifest.json',json.dumps(manifest, separators=(',', ':')).encode())]:
            hashes[filename] = emit(folder, worker, filename, [content])
        emit(folder, worker, 'weights.sha256', [''.join(f'{v}  {k}\n' for k,v in sorted(hashes.items())).encode()])
    print('Completed both ranks', flush=True)


if __name__ == '__main__':
    main()

"""Compare checkpoint positions, using identical inputs with and without a waiting peer.

Run on an idle tuned pair. This displaces the eight resident histories.
Keep logs private. Launch order differs, so do not compare wall time.
"""
import argparse
import json
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('url')
    args = p.parse_args()
    sys.path.insert(0, str(args.root / 'q26/bench'))
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
    import bench
    from replay import probe
    probe.b = bench
    bench.base = args.url.rstrip('/')
    bench.args = argparse.Namespace(temp=0, save=None, timeout=300)
    h = json.loads(bench.get('health'))
    if (h['lanes'], h['context_length'], h['pool_tokens']) != (8, 524288, 4194304):
        raise RuntimeError('Expected eight 512K slots')
    shared = bench.history(0, 27000)
    shared[0]['content'] = 'Retention probe. ' + shared[0]['content']
    requests = []
    for i in range(2):
        private = (' red' if i == 0 else ' blue') * 500
        req = bench.chat(shared + [dict(role='assistant', content=bench.tickets[0]),
                                   dict(role='user', content=private + ' ' + bench.job('code', i))], 48)
        requests.append(req)
    jobs = probe.sampled(requests)

    def rotate(label):
        probe.wave(label, [bench.chat(f'{label} {i}. Count from one to thirty.', 24) for i in range(8)])

    rotate('clear-a')
    a = probe.wave('solo-origin', jobs[:1]) + probe.wave('solo-branch', jobs[1:])
    retry = probe.wave('solo-retry', jobs[:1])[0]
    if retry['cached'] != retry['prompt'] or retry['output_hash'] != a[0]['output_hash']:
        raise RuntimeError('Branch displaced the original or changed its answer')
    rotate('clear-b')
    b = probe.wave('together', jobs)
    if a[0]['cached'] or min(row['cached'] for row in b):
        raise RuntimeError('Origin already cached. Retry with an empty deployment.')
    for before, after in zip(a, b):
        for key in ('input_hash', 'output_hash', 'output', 'finish'):
            if before[key] != after[key]:
                raise RuntimeError(f'{key} drift')
    old, new = a[1]['cached'], max(row['cached'] for row in b)
    if old != 21504 or new != 25600:
        raise RuntimeError(f'Unexpected checkpoint positions {old} -> {new}')
    print(f'Both outputs matched. Reused {old} -> {new}.', file=sys.stderr)


if __name__ == '__main__':
    main()

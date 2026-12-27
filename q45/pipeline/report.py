"""Report matched output digests, delivery rate, and proposal acceptance."""
from pathlib import Path
import collections
import csv
import json
import sys

root = Path(sys.argv[1])


def rows(name):
    return [json.loads(line) for line in (root / (name + '.jsonl')).read_text().splitlines()]


ref = {r['job']: r for r in rows('pipebase')}
wide = rows('widebase')
out = csv.writer(sys.stdout, lineterminator='\n')
out.writerow(['build', 'mode', 'job', 'concurrency', 'prompt', 'cached', 'output',
              'first_ms', 'decode_tps', 'accepted', 'drafted', 'matched', 'total'])
groups = collections.defaultdict(list)
for label in ('pipebase', 'plain', 'reuse', 'trace', 'cross', 'combined'):
    for r in rows(label):
        same = ref[r['job']]['digest'] == r['digest']
        out.writerow([label, r['mode'], r['job'], 1, r['prompt'], r['cached'], r['out'],
                      r['ttft_ms'], r['tps'], r['accepted'], r['drafted'], int(same), 1])
        if label in ('cross', 'combined'):
            assert same and r['cached'] == r['prompt']
            groups[label, r['mode']].append(r)
for label in ('widebase', 'plain-wide', 'reuse-wide'):
    for a, b in zip(wide, rows(label), strict=True):
        assert a['job'] == b['job'] and a['n'] == b['n']
        assert all(c is not False for c in b['correct'])
        same = sum(x == y for x, y in zip(a['hashes'], b['hashes'], strict=True))
        stats = b['stats']
        out.writerow([label, '', b['job'], b['n'], '', b['cached'], sum(b['tokens']),
                      max(b['ttft_ms']), b['tps'], int(stats['mtp_accepted_total']),
                      int(stats['mtp_drafted_total']), same, b['n']])
for label in ('stable-repeat', 'reuse-repeat'):
    for r in rows(label)[1:]:
        assert wide[4]['hashes'] == r['hashes']
        out.writerow([label, '', r['job'], r['n'], '', r['cached'], sum(r['tokens']),
                      max(r['ttft_ms']), r['tps'], int(r['stats']['mtp_accepted_total']),
                      int(r['stats']['mtp_drafted_total']), r['n'], r['n']])
for (label, mode), group in sorted(groups.items()):
    assert collections.Counter(r['job'] for r in group) == {f'code{i}': 2 for i in range(4)}
    rate = sum(r['out']-1 for r in group) / sum(r['seconds'] for r in group)
    accept = sum(r['accepted'] for r in group) / sum(r['drafted'] for r in group)
    print(f'{label} mode={mode} pooled={rate:.2f} tok/s acceptance={accept:.2%}', file=sys.stderr)

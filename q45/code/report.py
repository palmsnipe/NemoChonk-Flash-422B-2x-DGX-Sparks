"""Compare paired synthetic runs. Fail on drift in request or output fingerprints."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys


def load(directory, name):
    waves = {}
    for suffix in ('', '-long'):
        with (directory / f'{name}{suffix}.jsonl').open() as f:
            for line in f:
                wave = json.loads(line)
                assert wave['name'] not in waves
                waves[wave['name']] = wave
    return waves


def ordered(wave):
    rows = wave['rows']
    assert all(r['finish'] in ('length', 'stop') and r['output'] > 0 for r in rows)
    return {r['input_hash']: (r['output_hash'], r['output']) for r in rows}


def consistency(waves):
    sources = [[ordered(waves[f'P{i}-token{s}']) for s in range(423, 487)] for i in (5, 2)]
    assert sources[0] == sources[1]
    donors = [waves[f'P{i}-token423']['rows'][0] for i in (5, 2)]
    assert all(r['cached'] == 12272 and r['prompt'] == 12341 for r in donors)
    for suffix in ('sample', 'greedy'):
        assert ordered(waves['P5-' + suffix]) == ordered(waves['P2-' + suffix])
    ref = ordered(waves['solo-8'])
    compared = 0
    for name in ('solo-1', 'solo-2', 'solo-4', 'reverse', 'mixed'):
        for req, answer in ordered(waves[name]).items():
            if req in ref:
                assert answer == ref[req], (name, req)
                compared += 1
    assert compared == 19
    return [round(x['first']*1000, 1) for x in donors]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('directory', type=Path)
    ap.add_argument('a')
    ap.add_argument('b')
    ap.add_argument('--release', type=Path, help='Optional v0.10.0 sustained.py JSONL for comparison')
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    runs = [load(args.directory, label) for label in (args.a, args.b)]
    for label, series in zip([args.a, args.b], runs):
        print(label, 'replay ms', consistency(series), file=sys.stderr)
    for source in (5, 2):
        for suffix in ['sample', 'greedy'] + [f'token{i}' for i in range(423, 487)]:
            name = f'P{source}-{suffix}'
            assert ordered(runs[0][name]) == ordered(runs[1][name]), name
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['wave', 'requests', 'same_output', 'ref_tps', 'fast_tps', 'ref_accepted',
                     'ref_drafted', 'fast_accepted', 'fast_drafted', 'ref_cached', 'fast_cached'])
    for prefix in ('solo-', 'code-', 'sample-', 'repeat-entropy-', 'python-'):
        names = [k for k in runs[0] if k.startswith(prefix)]
        assert len(names) == (4 if prefix == 'solo-' else 3)
        matched = total = 0
        for k in names:
            a, b = [d[k] for d in runs]
            ref, new = ordered(a), ordered(b)
            assert ref.keys() == new.keys() and len(ref) == len(a['rows'])
            both = sum(ref[h] == new[h] for h in ref)
            matched += both
            total += len(new)
            cached = [sum(r['cached'] == r['prompt'] for r in w['rows']) for w in (a, b)]
            assert cached == [len(ref)]*2, (k, cached)
            writer.writerow([k, len(ref), both, a['tps'], b['tps'], a['accepted'], a['drafted'],
                             b['accepted'], b['drafted'], *cached])
        summary = ''
        if prefix != 'solo-':
            base, fast = [median(d[k]['tps'] for k in names) for d in runs]
            summary = f'{base:.2f} -> {fast:.2f} ({(fast/base-1)*100:+.1f}%)'
        print(prefix, f'{matched}/{total}', summary, file=sys.stderr)
        if matched != total:
            raise SystemExit('Output mismatch. Inspect raw evidence before considering promotion.')

    if args.release:
        with args.release.open() as f:
            release = {w['name']: w for w in map(json.loads, f)}
        rates = []
        for i in range(3):
            name = f'python-{i}'
            ref = ordered(runs[0][name])
            wave = release[name]
            baseline = ordered(wave)
            assert ref.keys() == baseline.keys() and len(baseline) == len(wave['rows']) == 8
            assert all(r['cached'] == r['prompt'] for r in wave['rows'])
            rates.append(wave['tps'])
            identical = sum(baseline[k] == ref[k] for k in ref)
            print('release', name, wave['tps'], 'same outputs as reference', identical, file=sys.stderr)
        print('release median', median(rates), file=sys.stderr)


if __name__ == '__main__':
    main()

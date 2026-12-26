"""Compare synthetic measurements by request and content fingerprints."""
import csv
import json
from pathlib import Path
from statistics import median
import sys


def read(file):
    runs = {}
    for line in file.read_text().splitlines():
        d = json.loads(line)
        assert d['name'] not in runs
        assert all(r['finish'] in ('stop', 'length') and r['output'] for r in d['rows'])
        runs[d['name']] = d
    return runs


def match(lhs, rhs):
    index = {r['input_hash']: r for r in rhs}
    pairs = [(r, index[r['input_hash']]) for r in lhs if r['input_hash'] in index]
    return [sum(a['output_hash'] == b['output_hash'] and a['output'] == b['output']
                for a, b in pairs), len(pairs)]


def groups(d):
    for group, stem in [('greedy', 'code-'), ('sampled', 'sample-'), ('entropy', 'repeat-entropy-')]:
        if stem+'0' not in d:
            continue
        waves = [d[stem+str(i)] for i in range(3)]
        rows = [r for w in waves for r in w['rows']]
        assert all(len(w['rows']) == 8 for w in waves)
        def total(key):
            return sum(w[key] for w in waves)

        rounds = total('wide8_rounds')
        assert rounds > 0
        rates = [w['tps'] for w in waves]
        yield [group, *rates, median(rates), total('wide8_accepted'), total('wide8_drafts'), rounds,
               round(total('wide8_drafts') / (8 * rounds), 3),
               round(100 * total('wide8_accepted') / total('wide8_drafts'), 2),
               sum(r['prompt'] == r['cached'] for r in rows)]


def describe(name, d, w):
    if 'P5-token423' in d:
        donors = [[d[f'P{i}-token{j}']['rows'][0] for j in range(423, 487)] for i in (5, 2)]
        hits = match(*donors)
        assert hits[1] == 64
        print(name, 'donor matches', hits, 'reused, TTFT ms',
              [(a[0]['cached'], round(a[0]['first']*1000, 1)) for a in donors], file=sys.stderr)
    if 'solo-8' in d:
        ref = d['solo-8']['rows']
        counts = [match(d[k]['rows'], ref) for k in ('solo-1', 'solo-2', 'solo-4', 'reverse', 'mixed')]
        assert [v[1] for v in counts] == [1, 2, 4, 8, 4]
        print(name, 'regrouped', [sum(v) for v in zip(*counts)], 'C1/2/4/8',
              [d[f'solo-{n}']['tps'] for n in (1, 2, 4, 8)], file=sys.stderr)
    for group in groups(d):
        w.writerow([name, *group])


def main():
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['profile', 'workload', 'run1', 'run2', 'run3', 'median_tps', 'c8_accepted',
                     'c8_drafts', 'c8_rounds', 'c8_depth', 'c8_accept_pct', 'full_hits_of_24'])
    results = {p.stem: read(p) for p in map(Path, sys.argv[1:])}
    for name, d in results.items():
        describe(name, d, writer)
    for a, b in [('grid', 'adaptive'), ('grid', 'direct'), ('split', 'entropy'), ('grid', 'split')]:
        if not {a, b} <= results.keys():
            continue
        for stem in ['solo-', 'sample-', 'code-', 'repeat-entropy-']:
            shared = results[a].keys() & results[b].keys()
            keys = [k for k in sorted(shared) if k.startswith(stem)]
            if keys:
                pairs = [match(results[a][k]['rows'], results[b][k]['rows']) for k in keys]
                assert all(pair[1] == len(results[a][k]['rows']) for pair, k in zip(pairs, keys))
                print(a, b, stem, [sum(v) for v in zip(*pairs)], file=sys.stderr)


if __name__ == '__main__':
    main()

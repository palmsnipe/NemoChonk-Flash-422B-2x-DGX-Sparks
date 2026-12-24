"""Check two complete eight-extended runs, report CSVs and flag mismatched answers."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def schedule():
    orders = ((1, 2, 4, 8), (8, 4, 2, 1), (2, 8, 1, 4), (4, 1, 8, 2), (8, 1, 4, 2))
    for target in (65536, 131072):
        yield f'retrieve-{target}', 8
        for kind, count in (('code', 5), ('copy', 3)):
            yield f'prime-{kind}-{target}', 8
            for rep, order in enumerate(orders[:count]):
                for n in order:
                    yield f'repeat-{kind}-{target}-{n}-{rep}', n


def read(path):
    with path.open(encoding='utf-8') as f:
        waves = [json.loads(line) for line in f]
    if [(w['name'], len(w['rows'])) for w in waves] != list(schedule()):
        raise ValueError(f'{path} has missing or out-of-order measurements')
    if waves[0]['cached']:
        raise ValueError(f'{path} expected cold 64K archives on a fresh server')
    for w in waves:
        name = w['name']
        if any(sum(row[k] for row in w['rows']) != w[k] for k in ('prompt', 'cached')):
            raise ValueError(f'{path} inconsistent per-client counters in {name}')
        if name == 'prime-code-131072' and any(r['cached'] != 129024 for r in w['rows']):
            raise ValueError(f'{path} inconsistent 128K priming checkpoint')
        if name.startswith('retrieve-'):
            target = int(name.split('-')[1])
            if any(r['prompt'] != target for r in w['rows']):
                raise ValueError(f'{path} unexpected archive size in {name}')
        if name.startswith(('retrieve-', 'repeat-copy-')) and w['ok'] is not True:
            raise ValueError(f'{path} failed answer check in {name}')
        if not name.startswith('repeat-'):
            continue
        _, kind, target, width, _ = name.split('-')
        if w['peak_decoding'] != int(width) or w['cached'] != w['prompt']:
            raise ValueError(f'{path} incomplete concurrency or cache reuse in {name}')
        if target == '65536':
            lengths = (52, 53) if kind == 'code' else (129,)
        else:
            lengths = (39, 40) if kind == 'code' else (116,)
        for r in w['rows']:
            expected = (192, 'length') if kind == 'code' else (96, 'stop')
            if r['cached'] != r['prompt'] or (r['output'], r['finish']) != expected:
                raise ValueError(f'{path} incomplete response or cache reuse in {name}')
            if r['prompt'] - int(target) not in lengths:
                raise ValueError(f'{path} unexpected prompt length in {name}')
    return waves


def compare(stable, topk, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = {}
    changed = 0
    with (out/'waves.csv').open('w', newline='', encoding='utf-8') as f:
        write = csv.writer(f, lineterminator='\n').writerow
        write(['build', 'wave', 'clients', 'peak_decode', 'prompt', 'cached', 'output',
               'matches', 'decode_tps', 'median_ttft_ms', 'prefill_tps', 'rounds', 'drafted',
               'accepted', 'output_hashes'])
        for a, b in zip(stable, topk):
            name = a['name']
            pairs = list(zip(a['rows'], b['rows']))
            if any(x['input_hash'] != y['input_hash'] for x, y in pairs):
                raise ValueError(f'{name} prompts differ')
            if (a['prompt'], a['cached']) != (b['prompt'], b['cached']):
                raise ValueError(f'{name} inconsistent prompt or cache totals')
            matches = sum(x['output_hash'] == y['output_hash'] for x, y in pairs)
            changed += len(pairs) - matches
            timed = name.startswith('repeat-')
            if timed:
                _, kind, target, width, _ = name.split('-')
                groups.setdefault((int(target), kind, int(width)), []).append((a, b, matches))
            for label, w in (('stable', a), ('topk', b)):
                spec = w['speculation']
                write([label, name, len(pairs), w['peak_decoding'], w['prompt'], w['cached'],
                       sum(r['output'] for r in w['rows']), matches if label == 'topk' else len(pairs),
                       w['tps'] if timed else '', round(1000*w['ttft'], 3),
                       round(w['engine_pf'], 2) if w['engine_pf'] else '',
                       spec['decode_rounds_total'], spec['mtp_drafted_total'], spec['mtp_accepted_total'],
                       ' '.join(r['output_hash'] for r in w['rows'])])
    with (out/'medians.csv').open('w', newline='', encoding='utf-8') as f:
        write = csv.writer(f, lineterminator='\n').writerow
        write(['archive', 'workload', 'clients', 'batches', 'stable_tps', 'topk_tps',
               'change_pct', 'stable_min', 'stable_max', 'topk_min', 'topk_max',
               'stable_ttft_ms', 'topk_ttft_ms', 'matches', 'responses'])
        for key, items in sorted(groups.items()):
            a, b, hits = zip(*items)
            rates = [[w['tps'] for w in batch] for batch in (a, b)]
            old, new = map(median, rates)
            change = round(100*(new/old - 1), 2)
            firsts = [round(1000*median(w['ttft'] for w in batch), 2) for batch in (a, b)]
            write([*key, len(items), old, new, change, min(rates[0]), max(rates[0]),
                   min(rates[1]), max(rates[1]), *firsts, sum(hits), len(items)*key[2]])
            print(*key, old, new, change, sum(hits), len(items)*key[2])
    return changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stable', type=Path)
    p.add_argument('topk', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    changed = compare(read(args.stable), read(args.topk), args.out)
    if changed:
        raise SystemExit(f'{changed} output hashes differed, including priming responses')


if __name__ == '__main__':
    main()

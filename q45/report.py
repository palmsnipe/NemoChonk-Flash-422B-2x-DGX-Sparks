"""Compare the three deployments using v1.0's exact greedy request and answer hashes."""
import argparse
import csv
import json
import statistics
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
parser.add_argument('run', type=Path)
args = parser.parse_args()


def read(path):
    with path.open() as file:
        return {v['name']: v for v in map(json.loads, file)}


def tps(row):
    clients = row['rows']
    start = min(x['offset'] + x['first'] for x in clients)
    end = max(x['offset'] + x['wall'] for x in clients)
    return sum(x['output'] - 1 for x in clients) / (end - start)


ref = {}
with (args.source / 'results/v1/decode.csv').open() as f:
    for x in csv.DictReader(f):
        if x['build'] == 'Q45' and x['mode'] == 'greedy':
            key = f"{x['task']}-{x['rep']}-{x['c']}"
            ref.setdefault(key, []).append(x)

baseline = args.source / 'runs'
sessions = [read(baseline / 'p25.jsonl'), read(baseline / 'q45.jsonl'), read(args.run / 'compare.jsonl')]
local = sessions[-1]
matches = 0
total = 0
for name, rows in ref.items():
    if name not in local:
        continue
    data = local[name]
    if any(s[name]['cached'] != int(rows[0]['batch_cached']) for s in sessions):
        print('Different batch cache counts', name, [s[name]['cached'] for s in sessions])
    for i, (record, measured) in enumerate(zip(rows, data['rows'], strict=True)):
        if measured['input_hash'] != record['input_hash']:
            raise ValueError(f'v1.0 request mismatch {name}/{i}')
        matches += int(measured['output_hash'] == record['output_hash'])
        total += 1

print('Matched Q45 responses', matches, '/', total)
print('task clients  P25  Q45  sharded  vs_P25_pct  vs_Q45_pct')
for task in ('code','prose','json','copy'):
    for n in (1,2,4):
        keys = [f'{task}-{rep}-{n}' for rep in range(3)]
        if any(k not in local for k in keys):
            continue
        vals = []
        for run in sessions:
            ok = all(x['finish']=='length' and x['output']==192 and not x['think']
                     for k in keys for x in run[k]['rows'])
            vals.append(statistics.median(tps(run[k]) for k in keys) if ok else None)
        delta = [100*(vals[-1]/v-1) if vals[-1] and v else None for v in vals[:-1]]
        print(task,n,*['excluded' if v is None else f'{v:.2f}' for v in vals+delta])

for name in ('cold-32768','warm-32768','cold-131072','warm-131072'):
    if name in local:
        print(name,[(s[name]['ttft'],s[name]['cached'],s[name]['ok']) for s in sessions])
if (args.run/'sample.jsonl').exists():
    samples = [read(baseline/'p25-sampled.jsonl'), read(baseline/'q45-sampled.jsonl'), read(args.run/'sample.jsonl')]
    for k in samples[-1]:
        print(k,[(s[k]['tps'],s[k]['cached']) for s in samples])

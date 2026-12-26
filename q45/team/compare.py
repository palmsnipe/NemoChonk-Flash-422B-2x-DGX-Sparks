"""Check every finished stream from the common probe, coding and width suites."""
import argparse
import csv
import json
import sys


def load(path):
    data = {}
    with open(path) as f:
        for line in f:
            wave = json.loads(line)
            if 'rows' not in wave and wave['name'].endswith('-counters'):
                continue
            for i, row in enumerate(wave['rows']):
                key = wave['name'], i
                if key in data or row['finish'] not in ('length', 'stop') or not row['output']:
                    raise ValueError(f'Invalid response {path}, {key}')
                data[key] = (row['input_hash'], row['output_hash'], row['finish'], row['output'])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    parser.add_argument('reference')
    parser.add_argument('candidate')
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['suite', 'responses', 'matches'])
    for suffix, expected in [('', 277), ('-long', 32), ('-trace', 84)]:
        a, b = [load(f'{args.directory}/{name}{suffix}.jsonl')
                for name in (args.reference, args.candidate)]
        if a.keys() != b.keys() or len(a) != expected:
            raise SystemExit(f'Incomplete comparison for {suffix or "probe"}')
        matches = sum(a[k] == b[k] for k in a)
        out.writerow([suffix[1:] or 'probe', len(a), matches])
        if matches != len(a):
            raise SystemExit(f'Inspect mismatched responses for {suffix or "probe"}')


if __name__ == '__main__':
    main()

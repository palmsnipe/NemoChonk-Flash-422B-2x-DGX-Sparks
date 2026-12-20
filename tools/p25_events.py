"""Summarize one rank's P25_PROFILE=1 Docker log without recording prompt data."""
import argparse
import json
import re
import statistics
import sys
from collections import defaultdict


def summarize(lines, prefill_tokens):
    rank = None
    spans = defaultdict(list)
    chunks, matches = [], []
    for line in lines:
        if not line.startswith(('[PREFILL_PROF_EV ', '[MTP_EV ')):
            continue
        fields = {key: float(value) for key, value in re.findall(r'(\w+)=(-?[\d.]+)', line)}
        if rank is None:
            rank = int(fields['r'])
        if fields['r'] != rank:
            raise ValueError('Use a separate log for each rank')
        if line.startswith('[MTP_EV '):
            spans[int(fields['n']), int(fields['depth'])].append(fields)
            continue
        if fields['drop']:
            raise ValueError('Incomplete CUDA event trace')
        if not prefill_tokens:
            continue
        if not fields['off']:
            chunks = []
        elif not chunks or fields['off'] != chunks[-1]['off'] + chunks[-1]['B']:
            chunks = []
            continue
        chunks.append(fields)
        if fields['off'] + fields['B'] == prefill_tokens:
            matches.append(chunks[:])

    if rank is None:
        raise ValueError('No P25 CUDA events. Start with P25_PROFILE=1')
    result = {'rank': rank, 'sampled_rounds': []}
    if prefill_tokens:
        if len(matches) != 1:
            raise ValueError('Expected exactly one contiguous cold prefill of the given length')
        group, = matches
        result['chunks'] = len(group)
        result['prefill_ms'] = {
            k: round(sum(x[k] for x in group), 2)
            for k in group[0] if k not in {'r', 'off', 'B', 'spans', 'drop'}
        }
    for (n, depth), rows in sorted(spans.items()):
        medians = {k: round(statistics.median(x[k] for x in rows), 4)
                   for k in ('draft', 'target', 'verify')}
        result['sampled_rounds'].append(dict(streams=n, depth=depth, count=len(rows), median_ms=medians))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefill-tokens', type=int,
                        help='Sum a single cold prefill by profiled length, excluding the final token pair')
    args = parser.parse_args()
    print(json.dumps(summarize(sys.stdin, args.prefill_tokens), indent=2))

"""Summarize paired CUDA intervals after a trace run. Do not include ordinary requests."""
import csv
import statistics
import sys
from pathlib import Path


def rows(path):
    for line in Path(path).read_text().splitlines():
        if '[pipe] rank=' in line:
            yield {k: int(v) for k, v in (t.split('=') for t in line.split('[pipe] ')[1].split())}


data = [list(rows(file)) for file in sys.argv[1:]]
assert len(data) == 2 and data[0]
for left, right in zip(*data, strict=True):
    assert left['rank'] == 0 and right['rank'] == 1
    assert all(left[k] == right[k] for k in ('depth', 'mask', 'accepted'))
out = csv.writer(sys.stdout, lineterminator='\n')
keys = ['draft_us', 'verify_us', 'sample_us', 'sync_us', 'gap_us']
out.writerow(['rank', 'mask', 'rounds', 'accepted', 'drafted'] + ['median_' + k for k in keys])
for rank, series in enumerate(data):
    for mask in sorted({r['mask'] for r in series}):
        block = [r for r in series if r['mask'] == mask]
        out.writerow([rank, mask, len(block), sum(r['accepted'] for r in block),
                      sum(r['depth'] for r in block)] + [
            statistics.median(r[k] for r in block if r[k] >= 0) for k in keys])

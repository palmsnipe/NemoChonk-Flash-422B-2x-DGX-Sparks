"""Two waves of eight independent sampled JSON tasks. Run only on an idle server."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import sys
import threading

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
parser.add_argument('url')
args = parser.parse_args()
sys.path.insert(0, str(args.source/'q26/bench'))
import bench

bench.args = argparse.Namespace(timeout=120, temp=0.6, save=None)
bench.base = args.url


def test(i):
    items = [(i * 23 + j * 7 + 1) % 43 for j in range(12)]
    prompt = ('Convert these integers to a sorted JSON array in ascending order, preserving duplicates. '
              f'Respond with only the JSON array, no code fences or explanation. Input: {items}')
    body = bench.chat(prompt, 128)
    body.update(seed=423+i, top_p=0.95)
    _, row, reply, _ = bench.run(body, barrier)
    try:
        ok = json.loads(reply) == sorted(items)
    except ValueError:
        ok = False
    return dict(i=i, ok=ok, expected=sorted(items), answer=reply, finish=row['finish'], output=row['output'])


for rep in range(2):
    barrier = threading.Barrier(8)
    before = bench.metrics()
    assert before['requests_running'] == before['requests_waiting'] == 0
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(test, range(8)))
    after = bench.metrics()
    assert after['requests_started_total'] - before['requests_started_total'] == 8
    correct = sum(r['ok'] for r in rows)
    rounds = after['mtp_wide8_rounds_total'] - before['mtp_wide8_rounds_total']
    print(json.dumps(dict(correct=correct, rounds=rounds, rows=rows)), flush=True)
    assert correct == 8

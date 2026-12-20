"""Measure latency for a short job arriving behind a long cold prefill."""
import argparse
import concurrent.futures
import json
import random
import threading
import time

from bench import HTTP, metrics
from health import validate
from soak import ask


def run(base, seed):
    rng = random.Random(seed)
    requests = []
    codes = rng.sample(range(100000, 999999), 4)
    for i, size in enumerate((12288, 4096, 2048, 192)):
        data = ' '.join(str(rng.randrange(100000, 999999)) for _ in range(size))
        requests.append([dict(role='user', content=(
            f'{seed}-{i}. Ignore the following ledger. <ledger>{data}</ledger>\n'
            f'Your reference is {codes[i]}. Reply with just the six-digit reference number.'))])

    def health():
        with HTTP.open(base + '/health', timeout=10) as r:
            return json.load(r)

    validate(health(), idle=True)
    before = metrics(base)
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        first = pool.submit(ask, base, requests[0], threading.Barrier(1))
        while not health()['streams']['prefilling']:
            if first.done() or time.monotonic()-start > 15:
                raise RuntimeError('Could not observe cold prefill')
            time.sleep(0.02)
        barrier = threading.Barrier(3)
        futures = [first] + [pool.submit(ask, base, m, barrier) for m in requests[1:]]
        results = [f.result() for f in futures]
    elapsed = time.monotonic()-start
    after = metrics(base)
    if after['requests_started_total']-before['requests_started_total'] != 4:
        raise RuntimeError('Concurrent traffic detected')
    correct = [str(code) == text.strip() for code, (text, _, _) in zip(codes, results)]
    print(json.dumps(dict(seed=seed, correct=correct, tokens=[r[2] for r in results],
                          ttft_s=[r[1] for r in results], wall_s=round(elapsed, 3),
                          cached=after['prompt_tokens_cached_total']-before['prompt_tokens_cached_total'])))
    if not all(correct):
        raise RuntimeError('Incorrect reference returned')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='http://127.0.0.1:8888')
    p.add_argument('--seed', type=int, default=47892)
    args = p.parse_args()
    run(args.base.rstrip('/'), args.seed)

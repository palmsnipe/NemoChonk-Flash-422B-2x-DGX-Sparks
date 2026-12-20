"""Streaming TTFT and aggregate decode for short or independent 128K prompts."""
import argparse
import concurrent.futures
import json
import random
import statistics
import threading
import time
import urllib.request

MODEL = 'NemoChonk-Flash-422B-A24B-Preview'
TOPICS = ('how sailboats can travel upwind', 'the geology of Iceland',
          'compiler optimization', 'how astronomers measure stellar distances')
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def prompt(i, long, seed):
    task = (f'Write a detailed essay about {TOPICS[i]}, including concrete examples. '
            'Continue until the output limit.')
    if not long:
        return task
    rng = random.Random(seed + i)
    data = ' '.join(str(rng.randrange(100000, 999999)) for _ in range(43677))
    return f'Bench {i}. Ignore the following numeric ledger.\n<ledger>{data}</ledger>\n{task}'


def metrics(base):
    with HTTP.open(base + '/metrics', timeout=10) as r:
        return {line.split()[0].split(':')[1]: float(line.split()[1])
                for line in r.read().decode().splitlines()
                if line.startswith('tensorfold:') and line.split()[0].endswith('_total')}


def stream(args, index, barrier):
    content = prompt(index, args.long, args.seed)
    body = dict(model=MODEL, messages=[dict(role='user', content=content)],
                stream=True, temperature=1.0, top_p=1.0, min_p=0.005,
                enable_thinking=True, max_tokens=args.tokens,
                stream_options={'include_usage': True})
    req = urllib.request.Request(args.base + '/v1/chat/completions',
                                 json.dumps(body).encode(), {'Content-Type': 'application/json'})
    barrier.wait(30)
    start = time.monotonic()
    first = usage = finish = None
    with HTTP.open(req, timeout=1500) as r:
        for line in r:
            if not line.startswith(b'data: '):
                continue
            if line[6:].strip() == b'[DONE]':
                break
            event = json.loads(line[6:])
            if event.get('error'):
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                finish = choice.get('finish_reason') or finish
                d = choice.get('delta', {})
                if first is None and (d.get('content') or d.get('reasoning_content')):
                    first = time.monotonic()
        else:
            raise RuntimeError('Missing DONE event')
    end = time.monotonic()
    if not (usage and finish and first):
        raise RuntimeError('Missing content, usage or finish reason')
    if args.long and abs(usage['prompt_tokens'] - 131072) > 100:
        raise RuntimeError('Unexpected prompt size')
    return dict(prompt=usage['prompt_tokens'], tokens=usage['completion_tokens'],
                finish=finish, first=first, end=end, ttft=round(first-start, 3),
                decode_tps=round(usage['completion_tokens']/(end-first), 3))


def wave(args, n):
    with HTTP.open(args.base + '/health', timeout=10) as r:
        h = json.load(r)
    if (h['pool_tokens'], h['context_length'], h['lanes'], h['requests_running'],
        h['requests_waiting'], h['warming'], h['model']) != (4 * args.context, args.context, 4, 0, 0, False, MODEL):
        raise RuntimeError('Model busy, warming or different configuration')
    before = metrics(args.base)
    barrier = threading.Barrier(n)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
        rows = list(pool.map(lambda i: stream(args, i, barrier), range(n)))
    after = metrics(args.base)
    diff = {k: round(after[k] - before[k], 6) for k in before if after[k] != before[k]}
    if diff.get('requests_started_total') != n:
        raise RuntimeError('Concurrent traffic detected')
    total = sum(r['tokens'] for r in rows)
    elapsed = max(r['end'] for r in rows) - min(r['first'] for r in rows)
    print(json.dumps(dict(context=args.context, concurrency=n, tokens=total, aggregate_tps=round(total/elapsed, 3),
                          mean_ttft_s=round(statistics.mean(r['ttft'] for r in rows), 3),
                          counters=diff, streams=rows)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8888')
    parser.add_argument('--context', type=int, choices=(524288, 622592), default=524288)
    parser.add_argument('--long', action='store_true')
    parser.add_argument('--seed', type=int, default=203601)
    parser.add_argument('--tokens', type=int, default=400)
    parser.add_argument('waves', nargs='+', type=int, choices=[1, 2, 3, 4])
    opts = parser.parse_args()
    for count in opts.waves:
        wave(opts, count)

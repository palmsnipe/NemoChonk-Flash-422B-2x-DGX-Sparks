"""Streaming TTFT and aggregate decode for short or independent 128K prompts."""
import argparse
import concurrent.futures
import hashlib
import json
import random
import statistics
import threading
import time
import urllib.request

from health import CONTEXTS, MODEL, validate

TOPICS = ('how sailboats can travel upwind', 'the geology of Iceland',
          'compiler optimization', 'how astronomers measure stellar distances')
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def report(i):
    topic = ('moons of Jupiter', 'early computers', 'methods of food preservation', 'types of clouds')[i]
    return (f'Write a detailed report about {topic}. Use at least 1200 words, '
            'and begin with a numbered table of contents.')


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
    content = report(index) if args.report else prompt(index, args.long, args.seed)
    body = dict(model=MODEL, messages=[dict(role='user', content=content)],
                stream=True, temperature=0.01 if args.report else 1.0, top_p=1.0, min_p=0.005,
                enable_thinking=not args.report, max_tokens=args.tokens,
                stream_options={'include_usage': True})
    sample_seed = getattr(args, 'sample_seed', None)
    if sample_seed is not None:
        body['seed'] = sample_seed + index
    if args.nucleus:
        body.update(temperature=0.7, top_p=0.95)
    greedy = getattr(args, 'greedy', False)
    if greedy:
        body.update(temperature=0, top_p=1.0, min_p=0, enable_thinking=False)
    if args.stress:
        # Force varied continuations to exercise low-acceptance scheduling.
        # This is a stress workload, not a recommended chat preset.
        body.update(temperature=1.6, top_p=1.0, min_p=0, enable_thinking=False)
    req = urllib.request.Request(args.base + '/v1/chat/completions',
                                 json.dumps(body).encode(), {'Content-Type': 'application/json'})
    barrier.wait(30)
    start = time.monotonic()
    digest = hashlib.sha256() if greedy or sample_seed is not None else None
    first = usage = finish = None
    with HTTP.open(req, timeout=3600) as r:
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
                if digest is not None:
                    digest.update((d.get('reasoning_content') or '').encode())
                    digest.update((d.get('content') or '').encode())
                if first is None and (d.get('content') or d.get('reasoning_content')):
                    first = time.monotonic()
        else:
            raise RuntimeError('Missing DONE event')
    end = time.monotonic()
    if not (usage and finish and first):
        raise RuntimeError('Missing content, usage or finish reason')
    if args.report and usage['completion_tokens'] != args.tokens:
        raise RuntimeError('Report finished before the requested output length')
    if args.long and abs(usage['prompt_tokens'] - 131072) > 100:
        raise RuntimeError('Unexpected prompt size')
    row = dict(prompt=usage['prompt_tokens'], tokens=usage['completion_tokens'],
               finish=finish, first=first, end=end, ttft=round(first-start, 3),
               decode_tps=round(usage['completion_tokens']/(end-first), 3))
    if digest is not None:
        row['reply_sha256'] = digest.hexdigest()
    return row


def wave(args, n):
    with HTTP.open(args.base + '/health', timeout=10) as r:
        h = json.load(r)
    validate(h, args.context, idle=True)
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
    parser.add_argument('--context', type=int, choices=CONTEXTS, default=524288)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--long', action='store_true')
    mode.add_argument('--stress', action='store_true',
                      help='Exercise low draft acceptance at temperature 1.6 without thinking')
    mode.add_argument('--greedy', action='store_true',
                      help='Disable sampling and thinking and hash each streamed answer for comparisons')
    mode.add_argument('--report', action='store_true', help='Short prompts at temperature 0.01 without thinking')
    parser.add_argument('--nucleus', action='store_true',
                        help='Use temperature 0.7 and top-p 0.95 on the same prompt')
    parser.add_argument('--seed', type=int, default=203601)
    parser.add_argument('--sample-seed', type=int,
                        help='Pass a repeatable seed per wave and stream, and hash the streamed response')
    parser.add_argument('--tokens', type=int, default=400)
    parser.add_argument('waves', nargs='+', type=int, choices=[1, 2, 3, 4])
    opts = parser.parse_args()
    if opts.nucleus and (opts.report or opts.stress or opts.greedy):
        parser.error('--nucleus cannot be combined with --report, --stress or --greedy')
    first_seed = opts.sample_seed
    for i, count in enumerate(opts.waves):
        if first_seed is not None:
            opts.sample_seed = first_seed + 4 * i
        wave(opts, count)

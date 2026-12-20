"""Run four independent growing histories and check greedy answers and cache reuse."""
import argparse
import concurrent.futures
import json
import random
import re
import threading
import time
import urllib.request

from bench import HTTP, metrics
from health import CONTEXTS, MODEL, validate


def ask(base, messages, barrier):
    body = dict(model=MODEL, messages=messages, temperature=0, top_p=1, min_p=0,
                max_tokens=128, enable_thinking=False, stream=True, stream_options={'include_usage': True})
    req = urllib.request.Request(base+'/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    barrier.wait(10)
    start = time.monotonic()
    parts = []
    first = finish = usage = None
    with HTTP.open(req, timeout=600) as stream:
        for line in stream:
            if not line.startswith(b'data: '):
                continue
            if line[6:].strip() == b'[DONE]':
                break
            data = json.loads(line[6:])
            if data.get('error'):
                raise RuntimeError(data['error'])
            usage = data.get('usage') or usage
            for choice in data.get('choices', []):
                delta = choice.get('delta', {})
                if delta.get('reasoning_content') or delta.get('content'):
                    first = first or time.monotonic()
                parts.append(delta.get('content') or '')
                finish = choice.get('finish_reason') or finish
        else:
            raise RuntimeError('Missing stream terminator')
    if not first or not usage or finish != 'stop':
        raise RuntimeError('Incomplete answer')
    return ''.join(parts), round(first-start, 4), usage['prompt_tokens']


def check_reuse(turn, delta):
    # Each continuation appends ~22 tokens to a stable 5K+ history.
    if turn and delta.get('prompt_tokens_cached_total', 0) < 0.98 * delta['prompt_tokens_total']:
        raise RuntimeError(f'Less than 98% prefix reuse in round {turn}')


def main(base, turns, seed, context):
    rng = random.Random(seed)
    dialogs = [[] for _ in range(4)]
    codes = rng.sample(range(100000, 999999), 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for t in range(turns):
            with HTTP.open(base + '/health', timeout=10) as result:
                h = json.load(result)
            validate(h, context, idle=True)
            for i, dialog in enumerate(dialogs):
                if t == 0:
                    ledger = ' '.join(str(rng.randrange(100000, 999999)) for _ in range(1900+i*325))
                    prompt = (f'Inventory {i}. Ignore this data: <ledger>{ledger}</ledger>\n'
                              f'Your permanent ticket number is {codes[i]}. Reply with only your ticket number.')
                else:
                    prompt = f'Round {t}. Repeat only the six-digit permanent ticket number from my first message.'
                dialog.append(dict(role='user', content=prompt))
            before = metrics(base)
            barrier = threading.Barrier(4)
            results = list(pool.map(lambda m: ask(base, m, barrier), dialogs))
            after = metrics(base)
            delta = {k: after[k]-v for k, v in before.items() if after[k] != v}
            if delta.get('requests_started_total') != 4:
                raise RuntimeError('Unrelated traffic detected')
            correct = []
            for i, (answer, _, _) in enumerate(results):
                correct.append(re.findall(r'\d+', answer) == [str(codes[i])])
                dialogs[i].append(dict(role='assistant', content=answer))
            print(json.dumps(dict(turn=t, correct=correct, ttft=[r[1] for r in results],
                                  prompt=[r[2] for r in results], counters=delta)), flush=True)
            if not all(correct):
                raise RuntimeError(f'Unexpected ticket in round {t}')
            check_reuse(t, delta)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='http://127.0.0.1:8888')
    p.add_argument('--context', type=int, choices=CONTEXTS, required=True)
    p.add_argument('--turns', type=int, default=32)
    p.add_argument('--seed', type=int, default=27897)
    args = p.parse_args()
    main(args.base.rstrip('/'), args.turns, args.seed, args.context)

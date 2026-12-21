"""Check near-limit retrieval and exact cache reuse on an idle four-slot server."""
import argparse
import json
import random
import re
import time
import urllib.request

from bench import HTTP, metrics
from health import CONTEXTS, MODEL, validate

CODES = ('OCHRE-7083', 'MARINE-1852', 'SIERRA-9267')


# Three tokens per ledger entry with the pinned Tekken tokenizer, plus template overhead.
ENTRIES = {32768: 363, 131072: 1455, 262144: 2912, 276480: 3072, 524288: 5760, 622592: 6860, 1048576: 11590}


def ledger(seed, context=622592):
    rng = random.Random(seed)
    blocks = [' '.join(str(rng.randrange(100000, 999999)) for _ in range(ENTRIES[context]))
              for _ in range(30)]
    for i, label, code in zip((1, 14, 28), ('green', 'red', 'blue'), CODES):
        blocks[i] += f'\nThe shipping code for the {label} case is {code}.\n'
    # Give consecutive 32K probes distinct prefixes to keep cold trials independent.
    prefix = f'{seed} ledger\n' if context == 32768 else ''
    return (prefix + 'Find the three shipping codes in this ledger and return only the codes.\n'
            + '\n'.join(blocks)
            + '\nWhat are the shipping codes, green first then red then blue?')


def retrieve(base, prompt, context, codes=CODES):
    with HTTP.open(base + '/health', timeout=10) as r:
        h = json.load(r)
    validate(h, context, idle=True)
    body = dict(model=MODEL, messages=[dict(role='user', content=prompt)],
                temperature=0, top_p=1, min_p=0, enable_thinking=False,
                max_tokens=72, stream=True, stream_options={'include_usage': True})
    req = urllib.request.Request(base + '/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    before = metrics(base)
    text = []
    first = usage = finish = None
    start = time.monotonic()
    with HTTP.open(req, timeout=5400) as r:
        for line in r:
            if not line.startswith(b'data: '):
                continue
            if line[6:].strip() == b'[DONE]':
                break
            data = json.loads(line[6:])
            if data.get('error'):
                raise RuntimeError(data['error'])
            usage = data.get('usage') or usage
            for choice in data.get('choices', []):
                finish = choice.get('finish_reason') or finish
                delta = choice.get('delta', {})
                if delta.get('content') or delta.get('reasoning_content'):
                    first = first or time.monotonic()
                text.append(delta.get('content') or '')
        else:
            raise RuntimeError('Missing DONE event')
    after = metrics(base)
    if after['requests_started_total'] - before['requests_started_total'] != 1:
        raise RuntimeError('Concurrent traffic detected')
    if not first or not usage or finish != 'stop':
        raise RuntimeError('Incomplete stream')
    tokens = usage['prompt_tokens']
    hits = after['prompt_tokens_cached_total'] - before['prompt_tokens_cached_total']
    correct = tuple(re.findall(r'[A-Z]+-[0-9]{4}', ''.join(text))) == codes
    return dict(prompt_tokens=tokens, reused=hits, ttft_s=round(first-start, 3), correct=correct)


def check(base, prompt, cached, context=622592, probe=None):
    result = retrieve(base, prompt, context)
    print(json.dumps(result), flush=True)
    tokens = result['prompt_tokens']
    if (abs(tokens - (90*ENTRIES[probe or context]+75)) > 128
            or result['reused'] != (tokens if cached else 0) or not result['correct']):
        raise RuntimeError('Check prompt size, cached tokens and retrieved codes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8888')
    parser.add_argument('--context', type=int, choices=CONTEXTS, default=622592)
    parser.add_argument('--seed', type=int, default=71153)
    probes = parser.add_mutually_exclusive_group()
    for k in (32, 128, 256, 270):
        probes.add_argument(f'--probe-{k}k', dest='probe', action='store_const', const=k*1024,
                            help=f'Use a {k}K ledger on the same profile')
    args = parser.parse_args()
    size = args.probe or args.context
    prompt = ledger(args.seed, size)
    for cached in (False, True):
        check(args.base.rstrip('/'), prompt, cached, args.context, size)

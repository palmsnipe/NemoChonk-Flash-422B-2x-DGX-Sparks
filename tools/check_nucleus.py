"""Check top-p draft acceptance and isolation with one to four active streams."""
import argparse
import concurrent.futures
import json
import threading
import urllib.request

from bench import HTTP, metrics
from health import CONTEXTS, MODEL, validate

LABELS = ('SILVER', 'GOLD', 'COBALT', 'BRONZE')


def ask(base, index, barrier, sampled):
    label = LABELS[index]
    prompt = (f'Your assigned word is {label}. Write that word twenty times with a space '
              'between copies. Output nothing else.')
    payload = dict(model=MODEL, messages=[dict(role='user', content=prompt)],
                   temperature=(.31, .37, .43, .49)[index] if sampled else 0,
                   top_p=(.95, .92, .80, .68)[index], min_p=.005,
                   enable_thinking=False, stream=True, stream_options={'include_usage': True},
                   max_tokens=72)
    request = urllib.request.Request(base+'/v1/chat/completions', json.dumps(payload).encode(),
                                     {'Content-Type': 'application/json'})
    barrier.wait(10)
    chunks = []
    with HTTP.open(request, timeout=60) as response:
        for line in response:
            if not line.startswith(b'data: '):
                continue
            if line[6:].strip() == b'[DONE]':
                break
            delta = json.loads(line[6:])
            for choice in delta.get('choices', []):
                chunks.append(choice['delta'].get('content') or '')
        else:
            raise RuntimeError('Missing stream terminator')
    return ''.join(chunks).split() == [label] * 20


def main(base, context):
    for sampled in (True, False):
        for n in range(1, 5):
            with HTTP.open(base+'/health', timeout=10) as response:
                validate(json.load(response), context, idle=True)
            before = metrics(base)
            barrier = threading.Barrier(n)
            with concurrent.futures.ThreadPoolExecutor(n) as pool:
                ok = list(pool.map(lambda i: ask(base, i, barrier, sampled), range(n)))
            after = metrics(base)
            d = {k: v-before[k] for k, v in after.items() if k in before and v != before[k]}
            print(json.dumps(dict(clients=n, sampled=sampled, correct=ok, counters=d)), flush=True)
            if d.get('requests_started_total') != n or not all(ok):
                raise RuntimeError('Unexpected response or unrelated traffic')
            if not d.get('mtp_accepted_total') or (n >= 2 and not d.get('mtp_shared_rounds_total')):
                raise RuntimeError('Expected speculative decoding and accepted drafts')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', default='http://127.0.0.1:8888')
    p.add_argument('--context', type=int, choices=CONTEXTS, required=True)
    args = p.parse_args()
    main(args.base.rstrip('/'), args.context)

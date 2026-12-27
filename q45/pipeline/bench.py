"""One active lane within the eight-slot profile. Never execute generated text."""
import hashlib
import json
import sys
import time
import urllib.request as api

url, mode, *jobs = sys.argv[1:]
flags = int(mode)
tasks = ['Build a parser and validator for these inventory records',
         'Compute per-warehouse totals and flag anomalies',
         'Implement a filter with range query support',
         'Implement a chronological stock transfer simulator']


def metrics():
    with api.urlopen(url + '/metrics', timeout=10) as resp:
        rows = [line.decode().split() for line in resp]
    return {k[11:]: int(v) for pair in rows if len(pair) == 2
            for k, v in [pair] if k.startswith("tensorfold:") and v.isdigit()}


def run(job):
    i = int(job[-1])
    long = job.startswith('long')
    rows = (1640 + i) if long else 433
    prompt = ('Warehouse inventory, one item per row. Fields are item ID, warehouse ID, stock count, target count.\n'
              + ''.join(f'{k:04d},{(k*7)%21:02d},{k*53%113:03d},{k*19%78:03d}\n' for k in range(rows))
              + '\n' + tasks[i] + '. Write a production-quality Python 3 module with a command line interface, comprehensive docstrings, robust error handling, and at least 10 unit tests. Return only Python source.')
    if long:
        prompt = f'Archive {i}:\n' + prompt
    args = dict(model='NemoChonk-Flash-422B-A24B-Preview',
                messages=[dict(role='user', content=prompt)],
                max_tokens=64 if long else 192, temperature=1.0, seed=722+i,
                reasoning_effort='none', stream=True, stream_options={'include_usage': True})
    if flags >= 0:
        args['q45_pipeline'] = flags
    req = api.Request(url+'/v1/chat/completions', json.dumps(args).encode(),
                      {'Content-Type': 'application/json'})
    pre = metrics()
    assert pre['requests_running'] == pre['requests_waiting'] == 0
    out = hashlib.sha256()
    start = time.monotonic()
    first, done = None, False
    with api.urlopen(req, timeout=150) as resp:
        for line in resp:
            if not line.startswith(b'data:'):
                continue
            piece = line[5:].strip()
            if piece == b'[DONE]':
                done = True
                break
            ev = json.loads(piece)
            if ev.get('usage'):
                usage = ev['usage']
            for choice in ev['choices']:
                text = choice['delta'].get('content')
                if text:
                    first = first or time.monotonic()
                    out.update(text.encode())
    end = time.monotonic()
    post = metrics()
    assert done and first and post['requests_started_total'] - pre['requests_started_total'] == 1
    n = usage['completion_tokens']
    assert n == args['max_tokens']
    print(json.dumps(dict(mode=flags, job=job, prompt=usage['prompt_tokens'],
                          cached=usage['prompt_tokens_details']['cached_tokens'],
                          out=n, ttft_ms=round((first-start)*1000, 2),
                          seconds=round(end-first, 5), tps=round((n-1)/(end-first), 2),
                          drafted=post['mtp_drafted_total']-pre['mtp_drafted_total'],
                          accepted=post['mtp_accepted_total']-pre['mtp_accepted_total'],
                          digest=out.hexdigest())), flush=True)


with api.urlopen(url+'/health', timeout=10) as resp:
    h = json.load(resp)
assert (h['lanes'], h['context_length'], h['pool_tokens']) == (8, 524288, 4194304)
for item in jobs:
    run(item)

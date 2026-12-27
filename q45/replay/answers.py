"""A small sampled, concurrent, scored text check using distinct single-digit answers."""
import concurrent.futures
import json
import os
import sys
import threading
import urllib.request


def request(i):
    answer = (i * 3 + 1) % 10
    text = (f"The marker for row {i} is the digit {answer}. "
            f"Return only the digit for row {i}. No explanation, no punctuation.")
    payload = dict(model=model, seed=7000+i, messages=[dict(role='user', content=text)],
                   max_tokens=32, temperature=0.6, top_p=0.95, reasoning_effort='none')
    if "Q45_BENCH_MASK" in os.environ:
        payload["q45_serving"] = int(os.environ["Q45_BENCH_MASK"])
    req = urllib.request.Request(base+'/v1/chat/completions', json.dumps(payload).encode(),
                                 {'Content-Type': 'application/json'})
    barrier.wait(15)
    with urllib.request.urlopen(req, timeout=90) as response:
        obj = json.load(response)
    choice = obj['choices'][0]
    return choice['finish_reason'] == 'stop' and choice['message']['content'].strip() == str(answer)


if __name__ == '__main__':
    base = sys.argv[1].rstrip('/')
    with urllib.request.urlopen(base+'/health', timeout=10) as r:
        h = json.load(r)
    assert (h['lanes'], h['context_length'], h['pool_tokens']) == (8, 524288, 4194304)
    assert h['requests_running'] == h['requests_waiting'] == 0
    model = h['model']
    barrier = threading.Barrier(8)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        results = list(pool.map(request, range(8)))
    print(f'correct={sum(results)}/8')
    if not all(results):
        sys.exit(1)

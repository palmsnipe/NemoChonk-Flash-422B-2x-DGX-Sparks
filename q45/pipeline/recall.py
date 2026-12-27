"""Exercise staged KV across many chunks with a scored long-context answer."""
import json
import sys
import time
import urllib.request as api

url = sys.argv[1].rstrip("/")
with api.urlopen(url + "/health", timeout=10) as reply:
    h = json.load(reply)
assert (h["lanes"], h["context_length"], h["pool_tokens"]) == (8, 524288, 4194304)
assert h["requests_running"] == h["requests_waiting"] == 0
rows = [f"Item {i:05d}: {i*13%991:03d}\n" for i in range(8600)]
rows[352] = "The verification label for Redwood is SAPPHIRE.\n"
rows[7201] = "The verification label for Birch is COBALT.\n"
text = "".join(rows) + "\nGive only the verification labels for Redwood then Birch in uppercase, separated by a single space."
for mode in [0, 5]:
    data = dict(model=h['model'], q45_pipeline=mode, messages=[dict(role='user', content=text)],
                seed=9107, max_tokens=64, temperature=0.6, top_p=0.95, reasoning_effort='none')
    req = api.Request(url + '/v1/chat/completions', json.dumps(data).encode(),
                      {'Content-Type': 'application/json'})
    start = time.monotonic()
    with api.urlopen(req, timeout=240) as reply:
        response = json.load(reply)
    elapsed = time.monotonic() - start
    usage = response['usage']
    answer = response['choices'][0]['message']['content'].strip()
    print(json.dumps(dict(mode=mode, prompt=usage['prompt_tokens'],
                          cached=usage['prompt_tokens_details']['cached_tokens'],
                          elapsed=round(elapsed, 3), answer=answer)), flush=True)
    assert answer == 'SAPPHIRE COBALT'

"""Short graph routing, scored deterministic output and invalid mask check."""
import json
import sys
from urllib import error, request

base = sys.argv[1].rstrip('/')
with request.urlopen(base + '/health', timeout=10) as r:
    state = json.load(r)
assert (state['lanes'], state['context_length'], state['pool_tokens']) == (8, 524288, 4194304)


def sample(mode):
    body = dict(model=state['model'], q45_pipeline=mode,
                messages=[dict(role='user', content='Copy these digits exactly, no spaces or explanation: 314159265358979323846264338327950288419716939937510')],
                max_tokens=96, seed=1911, temperature=0.6, top_p=0.95, reasoning_effort='none')
    req = request.Request(base + '/v1/chat/completions', json.dumps(body).encode(),
                          {'Content-Type': 'application/json'})
    with request.urlopen(req, timeout=60) as r:
        choice = json.load(r)['choices'][0]
        assert choice['finish_reason'] == 'stop'
        return choice['message']['content'].strip()


try:
    sample(18)
except error.HTTPError as exc:
    assert exc.code == 400 and b'invalid pipeline flags' in exc.read()
else:
    raise AssertionError('requires Q45_PIPELINE=bench')
for mask in (0, 1, 4, 5, 2, 16):
    x = sample(mask)
    print(f'mask={mask} correct={x == "314159265358979323846264338327950288419716939937510"}', flush=True)
    if not mask:
        ref = x
    assert ref == x
assert ref == '314159265358979323846264338327950288419716939937510'

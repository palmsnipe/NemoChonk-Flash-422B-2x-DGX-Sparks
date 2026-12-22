"""On a fresh isolated 8-slot server, displace a ninth text session and restore the oldest."""
import argparse
import json
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
parser.add_argument('url')
args = parser.parse_args()
sys.path.insert(0, str(args.source / 'q26/bench'))
import bench

bench.base = args.url
bench.args = argparse.Namespace(temp=0, timeout=180, save=None)
state = json.loads(bench.get('health'))
assert state['lanes'] == 8 and state['pool_tokens'] == 4194304
assert state['context_length'] == 524288 and not state['warming']
assert not state['requests_running'] and not state['requests_waiting']
bench.tickets.extend(['152740', '873095', '731058', '528306', '719230'])
for step, index in enumerate([*range(9), 0]):
    body = bench.chat(bench.history(index, 16400 + 32 * index), 16)
    _, row, text, calls = bench.run(body)
    correct = text.strip() == bench.tickets[index] and not calls
    print(json.dumps(dict(row, index=index, correct=correct)), flush=True)
    assert correct and 16384 <= row['prompt'] <= 24576
    assert row['cached'] == (row['prompt'] if step == 9 else 0)

"""Run before and after a clean Q45_PERSIST=1 restart on an isolated test instance."""
import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
parser.add_argument('url')
parser.add_argument('phase', choices=['cold', 'restored'])
args = parser.parse_args()
sys.path.insert(0, str(args.source/'q26/bench'))
import bench

bench.args = argparse.Namespace(temp=0, timeout=240, save=None)
bench.base = args.url
health = json.loads(bench.get('health'))
assert health['lanes'] == 8 and health['pool_tokens'] == 4194304
assert not health['requests_running'] and not health['requests_waiting']
body = bench.chat(bench.history(0, 81880), 16)
_, row, text, calls = bench.run(body)
print(json.dumps(dict(row, correct=text.strip() == bench.tickets[0])))
assert not calls and text.strip() == bench.tickets[0]
assert 16384 <= row['prompt'] <= 86016
assert row['cached'] == (row['prompt'] if args.phase == 'restored' else 0)

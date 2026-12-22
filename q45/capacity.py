"""Exercise a combined working set larger than the v1.0 pool, with sibling reuse."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import sys
import threading
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
parser.add_argument('url')
args = parser.parse_args()
sys.path.insert(0, str(args.source / 'q45'))
from performance import bench
bench.base = args.url
bench.args = argparse.Namespace(timeout=1200, temp=0, save=None)
status = json.loads(bench.get('health'))
if status['warming'] or status['lanes'] != 4 or status['pool_tokens'] != 4194304:
    sys.exit('Need the four-slot sharded deployment')
common = ('Read the following background archive. The assignment follows the archive.\n<archive>'
          + bench.filler(8951, 270336) + '</archive>\n')
bodies = [bench.chat(common + f'Assignment {i}. Your ticket is {ticket}. '
                     + 'Ignore the archive and reply with only your six digit ticket.', 16)
          for i, ticket in enumerate(bench.tickets)]
for phase in ('fork', 'repeat'):
    before = bench.metrics()
    if before['requests_running'] or before['requests_waiting']:
        sys.exit('Other traffic is active')
    barrier = threading.Barrier(4)
    start = time.monotonic()
    peak = 0
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(bench.run, body, barrier) for body in bodies]
        while not all(job.done() for job in jobs):
            state = json.loads(bench.get('health'))
            peak = max(peak, state['requests_running'])
            time.sleep(.1 if time.monotonic()-start < 3 else 2)
        rows = [job.result() for job in jobs]
    after = bench.metrics()
    if after['requests_started_total'] - before['requests_started_total'] != 4:
        sys.exit('Concurrent traffic detected')
    cached = int(after['prompt_tokens_cached_total'] - before['prompt_tokens_cached_total'])
    prompts = [r[1]['prompt'] for r in rows]
    ok = [r[2].strip() == bench.tickets[i] for i,r in enumerate(rows)]
    print(json.dumps(dict(phase=phase, prompts=prompts, total=sum(prompts), peak_running=peak,
                          ttft=[r[1]['first'] for r in rows], cached=cached, correct=ok)), flush=True)
    if not all(ok) or min(prompts) <= 262144 or (phase == 'repeat' and cached != sum(prompts)):
        sys.exit('Failed ticket or incomplete reuse')

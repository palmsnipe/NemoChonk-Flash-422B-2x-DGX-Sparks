"""Matched v1.0 streaming benchmark plus distinct fixed-slot retrieval checks."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import statistics
import sys
import threading

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path, help='Alexbob0 v1.0 checkout')
parser.add_argument('url', help='Server root, without /v1')
parser.add_argument('suite', choices=['compare', 'vision-text', 'sample', 'stress', 'eight', 'eight-copy', 'eight-prefix', 'eight-mixed', 'eight-long', 'eight-drafts', 'eight-sampling', 'eight-sampled-sweep'])
parser.add_argument('--context', type=int, choices=(393216, 524288))
args = parser.parse_args()
sys.path.insert(0, str(args.source / 'q45'))
from performance import bench

bench.base = args.url
bench.args = argparse.Namespace(timeout=600, temp=0, save=None)
state = json.loads(bench.get('health'))
if args.suite.startswith('eight'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
    from health import validate
    bench.tickets.extend(['152740', '873095', '731058', '528306'])
    validate(state, args.context, slots=8, idle=True)
    if not json.loads(bench.get('vision/status'))['healthy']:
        sys.exit('Vision unavailable')
elif (state['warming'] or state['lanes'] != 4 or state['pool_tokens'] != 4194304
        or state['context_length'] != 1048576):
    sys.exit('Expected four ready 1M slots')


def wave(name, bodies, expected=None):
    before = bench.metrics()
    if before['requests_running'] or before['requests_waiting']:
        sys.exit('Another request is running')
    sync = threading.Barrier(len(bodies))
    with concurrent.futures.ThreadPoolExecutor(len(bodies)) as pool:
        jobs = [pool.submit(bench.run, body, sync) for body in bodies]
        peak = 0
        if args.suite.startswith('eight'):
            while concurrent.futures.wait(jobs, timeout=0.2).not_done:
                peak = max(peak, json.loads(bench.get('health'))['streams']['decoding'])
        batch = [job.result() for job in jobs]
    after = bench.metrics()
    if after['requests_started_total'] - before['requests_started_total'] != len(bodies):
        raise RuntimeError('Unexpected traffic')
    wide = {}
    for n in range(5, 9):
        keys = {k: f'mtp_wide{n}_{k}_total' for k in ('rounds', 'drafts', 'accepted')}
        if keys['rounds'] in after:
            counts = {k: int(after[m] - before[m]) for k, m in keys.items()}
            if counts['rounds']:
                wide[n] = counts
    origin = min(t for t, *_ in batch)
    rows = []
    for i, (start, row, answer, _) in enumerate(batch):
        if expected and answer.strip() != expected[i]:
            raise RuntimeError(f'{name} client {i} expected {expected[i]}, got {answer[:80]!r}')
        row['offset'] = start - origin
        rows.append(row)
    elapsed = max(r['offset'] + r['wall'] for r in rows) - min(r['offset'] + r['first'] for r in rows)
    tps = sum(r['output'] - 1 for r in rows) / elapsed
    first = statistics.median(r['first'] for r in rows)
    cached = int(after['prompt_tokens_cached_total'] - before['prompt_tokens_cached_total'])
    print(json.dumps(dict(name=name, peak_decoding=peak, wide=wide, tps=round(tps, 3), ttft=first, cached=cached,
                          ok=True if expected else None, rows=rows)), flush=True)
    print(name, round(tps, 2), 'TTFT', round(first, 4), 'cached', cached,
          'out', [r['output'] for r in rows], file=sys.stderr, flush=True)
    if name.startswith('cold-') and cached:
        raise RuntimeError('Cold case unexpectedly reused a prefix')


if args.suite == 'eight-prefix':
    # Cross the 6144-token checkpoint in every slot, then change only the tail.
    histories = [bench.history(i, 6656 + 16 * i) for i in range(8)]
    for phase in ('initial', 'repeat', 'append'):
        if phase == 'append':
            for h in histories:
                h[0]['content'] += ' No explanation.'
        wave(phase, [bench.chat(h, 16) for h in histories], bench.tickets)
elif args.suite in ('eight-copy', 'eight-mixed', 'eight-long'):
    # Ensure every lane generates an independently checkable sequence even
    # during wide speculative decode. No two inputs share a passage.
    passages = [bench.filler(2345 + i, 96).strip() for i in range(8)]
    prompts = [f'Copy the passage exactly. Output only the words inside <data>, no tags, '
               f'no punctuation, no introduction.\n<data>{x}</data>' for x in passages]
    if args.suite == 'eight-long':
        # Warm distinct prefixes beyond the 2,048-token short attention boundary.
        prompts = [f'Ignore the archive. <archive>{bench.filler(789 + i, 2200)}</archive>\n{p}'
                   for i, p in enumerate(prompts)]
        wave('warm-long', [bench.chat(p, 1) for p in prompts])
    bodies = [bench.chat(p, 144) for p in prompts]
    if args.suite == 'eight-long':
        wave('exact-copy', bodies, passages)
        # Replay the normal-attention graph with fresh per-lane sampler inputs.
        for i, body in enumerate(bodies):
            body.update(temperature=0.15 + 0.02 * i, top_p=0.90 + 0.01 * i,
                        min_p=0.005 * i, seed=317 + i)
        wave('sampled-long-copy', bodies, passages)
    elif args.suite == 'eight-mixed':
        for i, body in enumerate(bodies):
            if i % 2:
                body.update(temperature=0.2, top_p=0.95, seed=2200 + i)
        wave('mixed-copy', bodies, passages)
    else:
        wave('exact-copy', bodies, passages)
elif args.suite == 'eight-sampling':
    # Repeated width-eight top-p runs, alternating tasks. Warm each distinct batch.
    for rep in range(4):
        for task in ('code', 'prose'):
            bodies = [dict(bench.chat(bench.job(task, i % 4, 10 + i // 4), 192),
                           temperature=0.6, top_p=0.95, seed=771 + i + rep * 8)
                      for i in range(8)]
            wave(f'warm-{task}-{rep}', [dict(body, max_tokens=4) for body in bodies])
            wave(f'sampled-{task}-{rep}', bodies)
elif args.suite == 'eight-sampled-sweep':
    # Keep the first n clients identical across widths. Prime each batch
    # independently so prefix hits from a smaller width do not bias TTFT.
    for rep in range(2):
        for task in ('code', 'prose'):
            bodies = [dict(bench.chat(bench.job(task, i % 4, i // 4), 128),
                           temperature=0.6, top_p=0.95, seed=423 + i + rep * 8)
                      for i in range(8)]
            for n in (1, 2, 4, 6, 8):
                label = f'{task}-{rep}-{n}'
                wave('warm-' + label, [dict(body, max_tokens=4) for body in bodies[:n]])
                wave(label, bodies[:n])
elif args.suite == 'eight-drafts':
    # Same jobs, seeds and lengths for eager, captured and grouped builds.
    # Warm the eight lanes before timing either path.
    for task in ('code', 'prose'):
        bodies = [bench.chat(bench.job(task, i % 4, i // 4), 128) for i in range(8)]
        wave('warm-' + task, [dict(body, max_tokens=4) for body in bodies])
        for rep in range(2):
            for sample in (False, True) if not rep else (True, False):
                label = 'sample' if sample else 'greedy'
                wave(f'{label}-{task}-{rep}', [
                    dict(body, temperature=0.6 if sample else 0, top_p=0.95 if sample else 1.0,
                         seed=423 + i + rep * 8) for i, body in enumerate(bodies)
                ])
elif args.suite == 'eight':
    wave('smoke', [bench.chat('Give the result of 17 * 23 in digits only.', 16)], ['391'])
    messages = [bench.history(i, 1024 + i * 8) for i in range(8)]
    for phase in ('distinct', 'repeat', 'suffix'):
        if phase == 'suffix':
            for msg in messages:
                msg[0]['content'] += ' No explanation.'
        wave(phase, [bench.chat(msg, 16) for msg in messages], bench.tickets)
    for rep in range(2):
        for task in ('code', 'prose'):
            for n in (1, 2, 4, 6, 8):
                wave(f'{task}-{rep}-{n}', [
                    bench.chat(bench.job(task, i % 4, i // 4), 128) for i in range(n)
                ])
    bench.args.temp = 0.6
    wave('sampled-8', [bench.chat(bench.job('code', i % 4, 2 + i // 4), 64) for i in range(8)])
elif args.suite in ('compare', 'vision-text'):
    short = args.suite == 'vision-text'
    tasks = ('code', 'prose') if short else ('code', 'prose', 'json', 'copy')
    sizes = (8192,) if short else (32768, 131072)
    wave('smoke', [bench.chat('Give the result of 17 * 23 in digits only.', 16)], ['391'])
    for rep in range(2 if short else 3):
        for task in tasks:
            for n in (1, 2, 4):
                wave(f'{task}-{rep}-{n}', [bench.chat(bench.job(task, i, 0), 128 if short else 192) for i in range(n)])
    for size in sizes:
        msg = bench.history(0, size)
        msg[0]['content'] = f'Perf45-{size}. ' + msg[0]['content']
        for phase in ('cold', 'warm'):
            wave(f'{phase}-{size}', [bench.chat(msg, 16)], [bench.tickets[0]])
elif args.suite == 'sample':
    bench.args.temp = 0.6
    for n in (1, 2, 4):
        bodies = [bench.chat(bench.job('code', i, 1), 192) for i in range(n)]
        for body in bodies:
            body['top_p'] = .95
        wave(f'sampled-code-{n}', bodies)
else:
    for phase in ('distinct', 'repeat', 'suffix'):
        messages = [bench.history(i, 16384 + i * 128) for i in range(4)]
        if phase == 'suffix':
            for msg in messages:
                msg[0]['content'] += ' No explanation.'
        wave(phase, [bench.chat(msg, 16) for msg in messages], bench.tickets)

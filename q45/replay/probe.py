"""TP2 synthetic donor, batch and decode probes. Run on an idle pair."""
import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import sys
import threading


def wave(name, bodies):
    n = len(bodies)
    bar = threading.Barrier(n)
    before = b.metrics()
    if before['requests_running'] or before['requests_waiting']:
        raise RuntimeError('Other traffic')
    with cf.ThreadPoolExecutor(n) as pool:
        futures = [pool.submit(b.run, p, bar) for p in bodies]
        out = [f.result() for f in futures]
    after = b.metrics()

    def delta(k):
        return int(after[k] - before[k])

    if delta('requests_started_total') != n:
        raise RuntimeError('Other traffic')
    rows = [item[1] for item in out]
    span = max(t + meta['wall'] for t, meta, *_ in out) - min(t + meta['first'] for t, meta, *_ in out)
    rate = sum(r['output'] - 1 for r in rows) / max(span, 1e-6)
    spec = {k: delta('mtp_' + k + '_total') for k in
            ['accepted', 'drafted', 'wide8_accepted', 'wide8_drafts', 'wide8_rounds']}
    print(json.dumps(dict(name=name, rows=rows, tps=round(rate, 2), **spec)), flush=True)
    if '-token' not in name or name.endswith('423'):
        print(name, round(rate, 1), spec['accepted'], spec['drafted'],
              [r['cached'] for r in rows], file=sys.stderr, flush=True)
    return rows


def sampled(jobs):
    return [dict(p, temperature=0.6, top_p=0.95, seed=423+i) for i, p in enumerate(jobs)]


def archive(length):
    history = b.history(0, length-39)
    history[0]['content'] = history[0]['content'].replace('Project 0', f'Archive {length}')
    tasks = []
    for i in range(8):
        follow = [dict(role='assistant', content=b.tickets[0]),
                  dict(role='user', content=b.job('code', i%4, i//4))]
        tasks.append(b.chat(history + follow, 64))
    return tasks


def donors():
    req = archive(12288)
    for producer in (5, 2):
        label = f'P{producer}'
        wave(label+'-rotate', [b.chat(f'{label} probe {i}. '+b.job('code', i%4, i), 48) for i in range(8)])
        r = wave(label+'-source', [dict(req[producer], max_tokens=1)])[0]
        assert r['cached'] == 0
        for seed in range(423, 487):
            trial = dict(sampled(req)[1], seed=seed, max_tokens=1)
            row = wave(f'{label}-token{seed}', [trial])[0]
            assert row['output'] == 1 and (seed == 423 or row['prompt'] == row['cached'])
        wave(label+'-sample', [sampled(req)[1]])
        wave(label+'-greedy', [req[1]])


def suite(kind):
    if kind in ('internal', 'grid', 'adaptive'):
        donors()
    if kind == 'internal':
        return
    # Independent, short, fixed prompts for isolating sampling from shared snapshots.
    prompts = [b.chat(f'Office {i}. '+b.job('code', i%4, i//4), 96) for i in range(8)]
    wave('prime', [dict(p, max_tokens=16) for p in prompts])
    samples = sampled(prompts)
    for n in (1, 2, 4, 8):
        wave(f'solo-{n}', samples[:n])
    wave('reverse', samples[::-1])
    wave('mixed', [samples[i] if i%2 else prompts[i] for i in range(8)])
    if kind == 'direct':
        return
    jobs = archive(16384)
    wave('warm', [dict(p, max_tokens=16) for p in jobs])
    for j in range(3):
        for key, bodies in [('code', jobs), ('sample', sampled(jobs))]:
            wave(f'{key}-{j}', bodies)
    from v010.cases import entropy
    entropy(b, wave)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('url')
    parser.add_argument('mode', choices=['internal', 'grid', 'adaptive', 'direct', 'stable'])
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / 'q26/bench'))
    sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
    import bench as b
    b.base = args.url.rstrip('/')
    b.args = argparse.Namespace(temp=0, save=None, timeout=300)
    h = json.loads(b.get('health'))
    assert (h['lanes'], h['context_length'], h['pool_tokens']) == (8, 524288, 4194304)
    assert json.loads(b.get('vision/status'))['healthy']
    suite(args.mode)

"""Run the pinned P25 HTTP benchmark against either build on an idle cluster."""
import argparse
import importlib.util
import json
import sys
from hashlib import sha256
from pathlib import Path

from health import validate


def load(directory, name, digest):
    path = directory / (name + '.py')
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'Wrong source revision for {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(data, str(path), 'exec'), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='p25/bench from the pinned P25 checkout')
    parser.add_argument('--base', default='http://127.0.0.1:8888')
    parser.add_argument('--context', default=1048576, type=int)
    parser.add_argument('--quality-only', action='store_true',
                        help='Check the twelve fixed answers and emit their hashes without running the throughput suite')
    args = parser.parse_args()
    base = args.base.rstrip('/')
    suite = load(args.directory, 'bench_suite', '411eaad7757e65fbc5d0ab99649d37bffaebf327b5afc2d505d8db7f19ce91a4')
    quality = load(args.directory, 'quality', '6cfa0d0a80b3e3d4d1dc705714c7d6a308f1d32a2aff3c97d2522de9a7e07821')
    quality.base = base
    for name, prompt, expected in quality.tasks:
        validate(suite.health(base), args.context, idle=True)
        answer = quality.run(prompt, False)
        row = dict(case=name, ok=quality.grade(answer, expected))
        if args.quality_only:
            row['digest'] = sha256(answer.encode()).hexdigest()
        print(json.dumps(row), flush=True)
    if args.quality_only:
        return

    tasks = list(suite.CASES.items())
    if len(tasks) != 4:
        raise ValueError('Expected four benchmark prompts')
    for temp in (0.7, 0.):
        for n in (1, 2, 4):
            validate(suite.health(base), args.context, idle=True)
            # Replace all four in-memory histories to avoid scoring warm prompts.
            filler = [(str(i), f'{i} cleanup {temp}_{n}. Say OK.') for i in range(4)]
            suite.run_wave(base, filler, 4, 0., 1.)
            waves = [suite.run_wave(base, tasks[i:i+n], 128, temp, .95 if temp else 1.)
                     for i in range(0, 4, n)]

            def total(key):
                return int(sum(w['metrics'][key] for w in waves))

            if total('prompt_tokens_cached_total') or total('generation_tokens_total') != 512:
                raise RuntimeError('Unexpected cache hit or output length')
            print(json.dumps(dict(temp=temp, clients=n, tps=512/sum(w['wall'] for w in waves),
                                  draft=total('mtp_drafted_total'), accepted=total('mtp_accepted_total'))),
                  flush=True)


if __name__ == '__main__':
    main()

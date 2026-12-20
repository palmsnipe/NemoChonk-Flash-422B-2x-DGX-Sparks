"""Compare solo draft lengths over four topics before and after the sparse attention threshold."""
import argparse
from types import SimpleNamespace

import bench

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8888')
    args = SimpleNamespace(base=parser.parse_args().base, context=1048576, nucleus=True,
                           greedy=False, stress=False, report=False, long=False, tokens=160, seed=0)
    prompt = bench.prompt
    for turn in range(8):
        # Each ledger has a different first line to prevent a cache hit.
        prefix = '' if turn < 4 else f'Ignore ledger {turn}.\n' + ' 123456' * 1050 + '\n'
        bench.prompt = lambda i, long, seed: prefix + prompt(turn % 4, False, seed)
        args.sample_seed = 712485 + turn
        bench.wave(args, 1)

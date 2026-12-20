"""Exercise the 270K edit and a branch rewind on an idle max-context server."""

import argparse
import json
from types import SimpleNamespace
from unittest.mock import patch

import bench
from check_context import CODES, check, ledger, metrics, retrieve

SIZE = 276480
SEED = 82737
SUFFIX = ("\n\nCorrection to the format above. For each code also write a detailed analysis of how "
          "an inventory system can reliably store and validate these codes. Give at least 600 words.")


def branch(base, prompt, expected, label):
    result = retrieve(base, prompt, 1048576, expected)
    print(json.dumps(dict(case=label, **result)), flush=True)
    # The blue code in block 29 changes between the 43rd and 44th grid points.
    if not result['correct'] or result['reused'] != 43 * 6144:
        raise RuntimeError('Unexpected branch reuse or answer')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8888')
    args = parser.parse_args()
    base = args.base.rstrip('/')
    prompt = ledger(SEED, SIZE)
    for cached in (False, True):
        check(base, prompt, cached, 1048576, SIZE)
    opts = SimpleNamespace(base=base, context=1048576, report=False, nucleus=True,
                           stress=False, long=False, tokens=192, seed=SEED)
    before = metrics(base)
    with patch.object(bench, 'prompt', return_value=prompt + SUFFIX):
        bench.wave(opts, 1)
    after = metrics(base)
    if after['prompt_tokens_cached_total'] - before['prompt_tokens_cached_total'] != SIZE:
        raise RuntimeError('Edited prompt missed the final grid checkpoint')
    alt = 'SIERRA-1853'
    branch(base, prompt.replace(CODES[2], alt), (*CODES[:2], alt), 'changed-code')
    branch(base, prompt, CODES, 'original-code')


if __name__ == '__main__':
    main()

"""Validate the live model and the capacity of its four fixed slots."""
import argparse
import json
import sys

MODEL = 'NemoChonk-Flash-422B-A24B-Preview'
CONTEXTS = (524288, 622592, 1048576)
LANES = 4


def validate(status, context=None, *, idle=False):
    if context is None:
        context = status.get('context_length')
    if (context not in CONTEXTS or status.get('status') != 'ok'
            or status.get('warming', True) or status.get('model') != MODEL
            or status.get('lanes') != LANES or status.get('context_length') != context
            or status.get('pool_tokens') != LANES * context):
        raise RuntimeError('Unexpected model, readiness or capacity')
    if idle and (status.get('requests_running') != 0 or status.get('requests_waiting') != 0):
        raise RuntimeError('Benchmark needs an idle server')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=int, choices=CONTEXTS, default=524288)
    args = parser.parse_args()
    raw = sys.stdin.read().strip()
    if not raw:
        sys.exit(1)
    try:
        validate(json.loads(raw), args.context)
    except (RuntimeError, json.JSONDecodeError) as exc:
        sys.exit(str(exc))
    print(raw)

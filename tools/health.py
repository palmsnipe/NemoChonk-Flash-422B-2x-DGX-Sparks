"""Validate the live model and the capacity of its fixed slots."""
import argparse
import json
import sys

MODEL = 'NemoChonk-Flash-422B-A24B-Preview'
CONTEXTS = (524288, 622592, 1048576)
EIGHT_CONTEXTS = (393216, 524288)


def validate(status, context=None, *, idle=False, slots=4):
    if context is None:
        context = status.get('context_length')
    allowed = {4: CONTEXTS, 8: EIGHT_CONTEXTS}.get(slots, ())
    if (context not in allowed or status.get('status') != 'ok'
            or status.get('warming', True) or status.get('model') != MODEL
            or status.get('lanes') != slots or status.get('context_length') != context
            or status.get('pool_tokens') != slots * context):
        raise RuntimeError('Unexpected model, readiness or capacity')
    if idle and (status.get('requests_running') != 0 or status.get('requests_waiting') != 0):
        raise RuntimeError('Benchmark needs an idle server')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=int, choices=CONTEXTS + EIGHT_CONTEXTS, default=524288)
    parser.add_argument('--slots', type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    raw = sys.stdin.read().strip()
    if not raw:
        sys.exit(1)
    try:
        validate(json.loads(raw), args.context, slots=args.slots)
    except (RuntimeError, json.JSONDecodeError) as exc:
        sys.exit(str(exc))
    print(raw)

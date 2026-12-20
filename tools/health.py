import argparse
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--context', type=int, choices=(524288, 622592), default=524288)
ctx = parser.parse_args().context
raw = sys.stdin.read().strip()
if not raw:
    sys.exit(1)
h = json.loads(raw)
if (h.get("status") != "ok" or h.get("warming", True)
        or h.get("model") != "NemoChonk-Flash-422B-A24B-Preview"
        or h.get("lanes") != 4 or h.get("context_length") != ctx
        or h.get("pool_tokens") != 4 * ctx):
    sys.exit("Unexpected model, readiness or capacity")
print(raw)

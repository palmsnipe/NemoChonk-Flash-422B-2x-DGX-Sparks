import json
import sys

raw = sys.stdin.read().strip()
if not raw:
    sys.exit(1)
h = json.loads(raw)
if (h.get("status") != "ok" or h.get("warming", True)
        or h.get("model") != "NemoChonk-Flash-422B-A24B-Preview"
        or h.get("lanes") != 4 or h.get("context_length") != 524288
        or h.get("pool_tokens") != 2097152):
    sys.exit("Unexpected model, readiness or capacity")
print(raw)

from pathlib import Path
import json, struct, re
root = Path.cwd()
out = root/"mtp-native"/"native-mtp.safetensors"
with out.open("rb") as f:
    header=json.loads(f.read(struct.unpack("<Q",f.read(8))[0]))
keys = [k for k in header if k.startswith("mtp")]
assert len(keys)==2072
for rank in (0,1):
    source=root/"runtime"/f"rank{rank}.json"
    data=json.loads(source.read_text())
    wm=data["weight_map"]
    for k in keys:
        m=re.match(r"mtp_layers\.0\.experts\.(\d+)\.",k)
        if m and int(m[1])//256!=rank:
            continue
        assert k not in wm
        wm[k]="/mtp/native-mtp.safetensors"
    target=root/"runtime"/f"rank{rank}-native-mtp.json"
    target.write_text(json.dumps(data,separators=(",",":"))+"\n")
    print(target.name,len(wm),sum(k.startswith("mtp") for k in wm))

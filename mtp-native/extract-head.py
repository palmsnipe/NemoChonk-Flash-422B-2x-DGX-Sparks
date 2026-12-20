import hashlib
import json
import os
import pathlib
import re
import struct
import time
import urllib.request

REV = "5941d164b2d55751022d52304750b9878eafac29"
BASE = f"https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/resolve/{REV}/"
DIR = pathlib.Path(__file__).resolve().parent
CHUNK = 64 * 1024 * 1024

def request_range(shard, start, end):
    for attempt in range(5):
        try:
            req = urllib.request.Request(BASE + shard, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                if resp.status != 206 or not re.fullmatch(rf"bytes {start}-{end}/[0-9]+", resp.headers.get("Content-Range","")):
                    raise ValueError(f"Unexpected range response {resp.status}: {resp.headers.get('Content-Range')}")
                data = resp.read(end - start + 2)
                if len(data) != end-start+1:
                    raise ValueError("Short or oversized range")
                return data
        except (OSError, ValueError) as exc:
            if attempt == 4:
                raise
            print(f"Retrying {shard} at {start}: {type(exc).__name__}", flush=True)
            time.sleep(2 ** attempt)

with urllib.request.urlopen(BASE + "consolidated.safetensors.index.json", timeout=60) as resp:
    index = json.load(resp)["weight_map"]
keys = {k: v for k, v in index.items() if k.startswith("mtp")}
assert len(keys) == 2072, len(keys)
tensors = []
for shard in sorted(set(keys.values())):
    header_len = struct.unpack("<Q", request_range(shard, 0, 7))[0]
    assert 0 < header_len < 10_000_000
    header = json.loads(request_range(shard, 8, 7 + header_len))
    for name in keys:
        if keys[name] != shard:
            continue
        entry = header[name]
        a, b = entry["data_offsets"]
        assert a >= 0 and b > a
        assert entry["dtype"] in ("BF16", "F32", "U8")
        size = {"BF16": 2, "F32": 4, "U8": 1}[entry["dtype"]]
        for dim in entry["shape"]:
            assert isinstance(dim, int) and dim > 0
            size *= dim
        assert size == b-a
        tensors.append((shard, 8+header_len+a, 8+header_len+b, name, entry))
tensors.sort()
header = {"__metadata__": {"source": BASE, "description": "Original native MTP layer, byte-for-byte tensor data"}}
ranges = []
total = 0
for shard, start, end, name, entry in tensors:
    header[name] = {**entry, "data_offsets": [total, total+end-start]}
    total += end-start
    if ranges and ranges[-1][0] == shard and ranges[-1][2] == start:
        ranges[-1] = shard, ranges[-1][1], end
    else:
        ranges.append((shard,start,end))
raw = json.dumps(header, separators=(",", ":")).encode()
raw += b" " * (-len(raw) % 8)
prefix = struct.pack("<Q",len(raw)) + raw
out = DIR / "native-mtp.safetensors"
partial = DIR / "native-mtp.safetensors.partial"
print(f"Extracting {len(tensors)} tensors, {total/2**30:.3f} GiB from {len(ranges)} ranges",flush=True)
if out.exists():
    assert out.stat().st_size == len(prefix) + total
else:
    if not partial.exists():
        with partial.open("xb") as file:
            file.write(prefix)
    with partial.open("r+b") as file:
        assert file.read(len(prefix)) == prefix
        done = file.seek(0, os.SEEK_END) - len(prefix)
        assert 0 <= done <= total
        previous = 0
        for shard, start, end in ranges:
            offset = start + max(0, min(end-start,done-previous))
            previous += end-start
            while offset < end:
                last = min(offset + CHUNK, end) - 1
                block = request_range(shard, offset, last)
                file.write(block)
                file.flush()
                offset = last+1
                done += len(block)
                print(f"{done/2**30:.3f}/{total/2**30:.3f} GiB ({done/total:.1%})", flush=True)
        assert done == total
        os.fsync(file.fileno())
    partial.rename(out)
with out.open("rb") as file:
    sha = hashlib.file_digest(file, "sha256").hexdigest()
if sha != (DIR / "SHA256SUMS").read_text().split()[0]:
    raise ValueError("Native MTP checksum mismatch")
print(f"Completed {out}, sha256 {sha}", flush=True)

"""Pack the first 65,536 Tekken IDs from the native output matrix for draft use only."""
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file

ROWS = 32768
DIM = 5632
HEAD = "output_draft."
LEVELS = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
MID = (LEVELS[1:] + LEVELS[:-1]) / 2


def pack(weight):
    blocks = weight.float().reshape(-1, 32)
    if not torch.isfinite(blocks).all():
        raise ValueError("Nonfinite output weights")
    mag = blocks.abs()
    exp = torch.frexp(mag.amax(1, keepdim=True)).exponent - 3

    def encode(e):
        scale = torch.exp2(e.float())
        code = torch.bucketize(mag / scale, MID)
        loss = (LEVELS[code] * scale - mag).square().sum(1, keepdim=True)
        return code.byte(), loss

    lo, lo_loss = encode(exp)
    hi, hi_loss = encode(exp + 1)
    use_hi = hi_loss < lo_loss
    code = torch.where(use_hi, hi, lo) | ((blocks < 0).byte() << 3)
    scale = exp + use_hi.int() + 127
    if scale.min() < 1 or scale.max() > 254:
        raise ValueError("Scale out of E8M0 range")
    packed = code[:, ::2] | (code[:, 1::2] << 4)
    return packed.reshape(-1, DIM // 2), scale.byte().reshape(-1, DIM // 32)


def unpack(codes, scales):
    both = torch.stack((codes & 15, codes >> 4), -1).reshape(-1, 32)
    values = LEVELS.to(codes.device)[(both & 7).long()]
    values = torch.where(both >= 8, -values, values)
    return (values * torch.exp2(scales.float().reshape(-1, 1) - 127)).reshape(-1, DIM)


def build(src, dest):
    with safe_open(src, framework="pt", device="cpu") as f:
        head = f.get_slice("output.weight")
        if head.get_shape() != [262144, DIM] or head.get_dtype() != "BF16":
            raise ValueError("Expected the native NemoChonk preview BF16 output head")
        # A fixed BPE-rank prefix covers special tokens and all byte fallbacks.
        # Split alternating IDs so both ranks have exactly the same workload.
        chunks = [pack(head[i:i+1024]) for i in range(0, ROWS * 2, 1024)]
        codes, scales = (torch.cat(parts) for parts in zip(*chunks))
        for rank in (0, 1):
            path = dest / f"shortlist-rank{rank}.safetensors"
            ids = torch.arange(rank, ROWS * 2, 2, dtype=torch.int32)
            save_file({HEAD+"weight": codes[rank::2].contiguous(),
                       HEAD+"weight_scale": scales[rank::2].contiguous(),
                       HEAD+"token_ids": ids}, path)
            # Validate serialized nibbles, scale order and rank-local row mapping.
            data = load_file(path)
            if not torch.equal(data[HEAD+"token_ids"], ids):
                raise ValueError("Bad token map")
            err = ref = 0.
            for i in range(0, ROWS, 1024):
                sl = slice(i, i+1024)
                value = unpack(data[HEAD+"weight"][sl], data[HEAD+"weight_scale"][sl])
                expected = head[2*i:2*(i+1024)][rank::2].float()
                err += (value - expected).square().sum().item()
                ref += expected.square().sum().item()
            if not ref or not 0 <= err/ref < .025:
                raise ValueError("Draft head readback failed")
            print(f"rank={rank} rows={ROWS} relative_squared_error={err/ref:.8f}")
            manifest = json.loads((dest / f"rank{rank}-native-mtp.json").read_text())
            if manifest["rank"] != rank or any(k.startswith(HEAD) for k in manifest["weight_map"]):
                raise ValueError("Expected a matching full-head rank manifest")
            for key in data:
                manifest["weight_map"][key] = "/runtime/" + path.name
            (dest / f"rank{rank}-shortlist.json").write_text(json.dumps(manifest, separators=(",", ":"))+"\n")


if __name__ == "__main__":
    build(sys.argv[1], Path(sys.argv[2]))

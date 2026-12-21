"""Exercise both rank shards, greedy argmax and sampled scatter on a stopped Spark."""
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file
from shortlist import HEAD, DIM, ROWS, unpack
from verify_kernels import Module


def check(runtime):
    torch.manual_seed(3427)
    torch.backends.cuda.matmul.allow_tf32 = False
    shards = [load_file(runtime / f"shortlist-rank{i}.safetensors", device="cuda:0") for i in (0, 1)]
    # Trigger primary context creation before calling cuModuleLoad.
    mod = Module(str(runtime / "AllOpt.cubin"))
    ids = torch.cat([s[HEAD+"token_ids"] for s in shards])
    assert torch.equal(ids.view(2, -1).T.flatten(), torch.arange(2 * ROWS, device="cuda"))
    for b in (1, 2, 4):
        x = torch.randn((b, DIM), device="cuda").bfloat16()
        gathered = torch.empty((2, b, ROWS), dtype=torch.bfloat16, device="cuda")
        for rank, shard in enumerate(shards):
            codes, scale, tokens = [shard[HEAD+k] for k in ("weight", "weight_scale", "token_ids")]
            mod.run("tf_ml5_mxfp4_lm_head_logits", (128, b, 1), 128,
                    codes, scale, x, gathered[rank], b, ROWS, DIM, 128)
            ref = torch.cat([x.float() @ unpack(c, s).T
                             for c, s in zip(codes.split(1024), scale.split(1024))], dim=1)
            rel = torch.linalg.vector_norm(gathered[rank].float()-ref) / torch.linalg.vector_norm(ref)
            assert rel < .005, rel
            val = torch.empty((b, 256), device="cuda")
            idx = torch.empty_like(val, dtype=torch.int32)
            mod.run("tf_ml5_mxfp4_lm_head_argmax_part", (256, b, 1), 128,
                    codes, scale, tokens, x, val, idx, b, ROWS, DIM, 256)
            winner = idx.gather(1, val.argmax(1, keepdim=True)).flatten()
            assert torch.equal(winner, tokens[ref.argmax(1)])
            print(f"B={b} rank={rank} relative_L2={rel.item():.6f} argmax=ok")
        full = torch.full((b, 262144), -10000, dtype=torch.bfloat16, device="cuda")
        mod.run("tf_ml5_scatter_shortlist_bf16", (2 * ROWS * b // 256, 1, 1), 256,
                gathered, ids, full, b, ROWS, 2, 262144)
        assert torch.equal(full[:, ids.long()], gathered.transpose(0, 1).reshape(b, -1))
        assert (full[:, 2*ROWS:].float() < -9900).all()
        assert not torch.count_nonzero(full.float().softmax(1)[:, 2*ROWS:])
        print(f"B={b} scatter=ok")


if __name__ == "__main__":
    check(Path(sys.argv[1]))

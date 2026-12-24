"""CPU-only planner test. No GPU allocations. Never serve these sparse fixtures."""
import argparse
from collections import defaultdict
from pathlib import Path
import tempfile
import json
import subprocess
from pack import dimensions, entries, header, load, require, REVISION, GIB

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('base', type=Path)
p.add_argument('planner', type=Path)
args = p.parse_args()
tensors, _ = load(args.source)
params = json.loads((args.base/'params.json').read_text())
params.pop('mxfp4_pruned_experts', None)
params['layer_expert_hidden_dims'] = dimensions(tensors)
for rank in range(2):
    with tempfile.TemporaryDirectory(prefix='fitq-test-') as tmp:
        root = Path(tmp)
        (root/'params.json').write_text(json.dumps(params))
        wm, groups = {}, defaultdict(list)
        for item in entries(tensors, rank):
            name = 'shard%d.safetensors' % item[1]['shard']
            groups[name].append(item)
            wm[item[0]] = name
        weight = sum(e[4] for g in groups.values() for e in g)
        require(weight <= 81*GIB, 'Planner would undercount weights')
        for name, group in groups.items():
            with (root/name).open('wb') as f:
                f.write(header(group))
                f.truncate(f.tell()+sum(x[4] for x in group))
        idx = root/'manifest.json'
        idx.write_text(json.dumps(dict(rank=rank, schema='q45.fitq2.v1',revision=REVISION,weight_map=wm)))
        command = [args.planner, root, idx, str(rank), '8', '0']
        result = subprocess.run(command,stderr=subprocess.PIPE,text=True)
        print(result.stderr.strip())
        result.check_returncode()
        ctx, chunk, cache, budget, kv = map(int,result.stderr.split())
        require((ctx,chunk,cache)==(524288,4096,0) and kv==6*8*524288*652//1024, 'Geometry')
        total = budget/1048576 + 1.75
        print(f'rank={rank} weight={weight/GIB:.3f} GiB kv={kv/1048576:.3f} GiB total including reserve and vision={total:.3f} GiB')
        require(total <= 117,'Too large')
        wm.pop('layers.5.experts.%d.w1.weight'%(rank*256))
        idx.write_text(json.dumps(dict(rank=rank,schema='q45.fitq2.v1',revision=REVISION,weight_map=wm)))
        require(subprocess.run(command, capture_output=True).returncode != 0, 'Incomplete manifest accepted')

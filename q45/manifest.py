"""Adapt the pinned Alexbob0 hybrid layout to native MTP and rank-local draft rows."""
import argparse
import json
from pathlib import Path
import re
import struct
import sys
import tempfile

SHORTLIST = (
    '4e4d5e3649dd39fe8ea96ba7fde628a8bdf1176cfdd721ef72cb73c5cc6c9520',
    '35ba8aa049e0e35eb671928e9386067b96dd08ef57d3d6e00585cf6835512e33',
)


def header(path):
    with path.open('rb') as f:
        length, = struct.unpack('<Q', f.read(8))
        if not 0 < length < 128 << 20:
            raise ValueError(f'Invalid header in {path}')
        return json.loads(f.read(length))


def prepare(root, model, rank):
    from tools import prepare as mia
    from q45 import prepare as hybrid

    if model.name != mia.LOCK['revision']:
        raise ValueError('Unexpected EXL3 revision')
    mia.verify(model, False)
    main = {k: str(model/v) for k, v in mia.main_map(model, rank).items()}
    # Upstream validates the combined map size. Strip its draft entries before
    # adding the native head so no external MTP files or K3 masks are referenced.
    original = json.loads((root/f'tools/mtp-rank{rank}.json').read_text())
    if len(original) != 1589 or original.keys() & main.keys():
        raise ValueError('Invalid upstream map')
    target = hybrid.hybrid({**main, **original}, root/'models/ttgai', rank)
    for key, value in original.items():
        if target.pop(key) != value:
            raise ValueError(f'Unexpected hybrid mapping for {key}')
    native = root/'models/native-mtp.safetensors'
    short = root/f'models/shortlist-rank{rank}.safetensors'
    if mia.sha(short) != SHORTLIST[rank]:
        raise ValueError(f'Unexpected shortlist for rank {rank}')
    aux = {}
    for key in header(native):
        if key.startswith('mtp'):
            match = re.match(r'mtp_layers\.0\.experts\.(\d+)\.', key)
            if not match or int(match.group(1)) // 256 == rank:
                aux[key] = str(native)
    if len(target) != 73251 or len(aux) != 1048:
        raise ValueError('Unexpected target or native head dimensions')
    rows = header(short)
    for name, shape in [('token_ids', [32768]), ('weight', [32768, 2816]), ('weight_scale', [32768, 176])]:
        key = 'output_draft.' + name
        if rows[key]['shape'] != shape:
            raise ValueError(f'Unexpected {key} dimensions')
        aux[key] = str(short)
    if aux.keys() & target.keys():
        raise ValueError('Conflicting draft and target tensors')
    data = dict(schema='tensorfold.mistral5.multi_root_manifest.v2', rank=rank,
                model='NemoChonk-Flash-422B-A24B-Preview-Hybrid-EXL3-33L-MXFP4-3L-native-draft',
                revision=mia.LOCK['revision'], weight_map={**target, **aux})
    out = root/f'manifests/native{rank}'
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staging = Path(tmp)
        hybrid.config(model, staging)
        (staging/'manifest.json').write_text(json.dumps(data, separators=(',', ':')))
        for name in ['params.json', 'tekken.json', 'manifest.json']:
            (staging/name).replace(out/name)
    print(f'Validated {len(target)} target and {len(aux)} draft tensors for rank {rank}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('model', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root))
    for rank in (0, 1):
        prepare(args.root, args.model, rank)

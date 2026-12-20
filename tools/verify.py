"""Validate the pinned local snapshot against the EXL3 file inventory."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
lock = json.loads(Path('runtime/checkpoint.json').read_text())
if root.name != lock['revision']:
    sys.exit('Unexpected checkpoint revision')
for name, spec in lock['files'].items():
    p = root/name
    if not p.is_file() or p.stat().st_size != spec['size']:
        sys.exit(f'Missing or truncated: {name}')
    if '--full' in sys.argv or name.endswith('.json'):
        with p.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != spec['sha256']:
                sys.exit(f'Checksum mismatch: {name}')
print('Snapshot checked:', len(lock['files']), 'files')

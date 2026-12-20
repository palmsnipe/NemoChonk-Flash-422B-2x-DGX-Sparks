"""Send only verified snapshot files and the referenced HF objects to rsync."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
lock = json.loads(Path('runtime/checkpoint.json').read_text())
snapshot = root/'snapshots'/lock['revision']
for name in lock['files']:
    path = snapshot/name
    resolved = path.resolve(strict=True)
    if path.is_symlink():
        if resolved.parent != root/'blobs' or path.readlink().is_absolute():
            sys.exit('Expected a standard relative Hugging Face blob symlink')
        print(resolved.relative_to(root))
    elif resolved.parent != snapshot:
        sys.exit('Unexpected snapshot directory')
    print(path.relative_to(root))

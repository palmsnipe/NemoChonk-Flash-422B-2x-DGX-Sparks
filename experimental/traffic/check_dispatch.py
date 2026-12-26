"""Validate the first-use shared verification records from the two TP ranks."""

import re
import sys
from pathlib import Path

RECORD = re.compile(
    r"\[Traffic\] replay n=(\d+) rows=(\d+) graph=(true|false) w1=(\w+) w2=(\w+)"
)


def observed(path):
    seen = {}
    for line in path.read_text().splitlines():
        if "[Traffic] replay" not in line:
            continue
        match = RECORD.search(line)
        if not match:
            raise ValueError(f"Malformed dispatch record in {path}")
        n, rows, graph, up, down = match.groups()
        n, rows = int(n), int(rows)
        if not (2 <= n <= 8 and 2 * n <= rows <= 24 and rows % n == 0):
            raise ValueError(f"Unexpected verification geometry {n}x{rows}")
        expected = ("stock", "stock")
        if n in (2, 8):
            expected = ("stock", "cache8") if rows <= 8 else ("cache16", "cache16")
        if (up, down) != expected:
            raise ValueError(f"Unexpected selection {match.group()} in {path}")
        seen[n, rows] = (graph, up, down)
    missing = {2, 4, 8} - {n for (n, rows), v in seen.items() if v[0] == "true"}
    if missing:
        raise ValueError(f"No captured graph replay for widths {missing} in {path}")
    return seen


if __name__ == "__main__":
    head, worker = (observed(Path(filename)) for filename in sys.argv[1:])
    if head != worker:
        raise SystemExit("Rank dispatch records differ")
    print(f"Dispatch matched on both ranks for {len(head)} shared verification shapes")

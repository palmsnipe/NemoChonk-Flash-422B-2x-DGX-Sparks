"""Create a new local CSV audit project. No T3 account or network required."""
import argparse
import csv
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='New project directory')
    dest = parser.parse_args().directory
    here = Path(__file__).resolve().parent
    dest.mkdir()
    with (dest / 'AGENTS.md').open('x', newline='') as out:
        out.write((here / 'audit.txt').read_text())
        writer = csv.writer(out, lineterminator='\n')
        for name in ('results', 'agents', 'isolated', 'profile', 'screen'):
            src = here.parent / 'v010' / (name + '.csv')
            shutil.copyfile(src, dest / src.name)
            out.write(f'\n### {src.name}\n')
            with src.open(newline='') as f:
                for row in csv.reader(f):
                    writer.writerow(row[:16])


if __name__ == '__main__':
    main()

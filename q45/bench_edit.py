"""Eight counterbalanced pairs per language. Keep every request except prediction identical."""
import argparse
import ast
import json
from pathlib import Path
import sys

from edit import with_prediction

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('source', type=Path)
parser.add_argument('url')
args = parser.parse_args()
sys.path.insert(0, str(args.source/'q26/bench'))
import bench

bench.args = argparse.Namespace(temp=0, timeout=120, save=None)
bench.base = args.url


def task(lang, i):
    if lang == 'python':
        original = '\n\n'.join(
            f'def normalize_{j}(value):\n    return value * {17+j} + {21+j+i}' for j in range(8))
        return ('In normalize_3 only, change the multiplier to 97.',
                original, original.replace('value * 20 +', 'value * 97 +'))
    values = {f'server_{j}': dict(port=3100+i+j, weight=30+j) for j in range(8)}
    original = json.dumps(values, indent=2)
    values['server_3']['weight'] = 97
    return 'Set only the weight of server_3 to 97.', original, json.dumps(values, indent=2)


def parse(lang, text):
    lines = text.strip().splitlines()
    if lines and lines[0].startswith('```') and lines[-1] == '```':
        lines = lines[1:-1]
    source = '\n'.join(lines)
    if lang == 'python':
        return ast.dump(ast.parse(source))
    return json.loads(source)


for lang in ('python', 'json'):
    for i in range(8):
        instruction, original, goal = task(lang, i)
        body = bench.chat(instruction + f' Return the entire updated {lang} file and nothing else, without Markdown.\n' + original, 360)
        answers = []
        for predict in ([False, True] if i % 2 == 0 else [True, False]):
            payload = with_prediction(body, original) if predict else body
            _, row, text, calls = bench.run(payload)
            try:
                correct = parse(lang, text) == parse(lang, goal)
            except (SyntaxError, ValueError):
                correct = False
            answers.append(text)
            print(json.dumps(dict(row, language=lang, pair=i, prediction=predict,
                                  correct=correct and not calls and row['finish']=='stop',
                                  identical=(text == answers[0]) if len(answers)==2 else None)), flush=True)

"""Run local packaging checks without GPUs, weights, or network access."""
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import bench
import check_context

ROOT = Path(__file__).resolve().parents[1]


class RecipeTests(unittest.TestCase):
    def test_scripts(self):
        for script in ROOT.glob('*.sh'):
            subprocess.run(['bash', '-n', str(script)], check=True)

    def test_health(self):
        status = dict(status='ok', warming=False, model=bench.MODEL,
                      lanes=4, context_length=524288, pool_tokens=2097152)
        for changes in ({}, {'warming': True}, {'lanes': 2}, {'context_length': 131072},
                        {'model': 'another'}, {'pool_tokens': 1048576}):
            p = subprocess.run(['python3', ROOT/'tools/health.py'],
                               input=json.dumps(status | changes), text=True, capture_output=True)
            self.assertEqual(p.returncode == 0, not changes)

    def test_config(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            shutil.copy(ROOT/'config.sh', tmp)
            for addr, valid in [('127.0.0.1', True), ('10.42.0.3', True),
                                ('0.0.0.0', False), ('8.8.8.8', False)]:
                local = (ROOT/'local.sh.example').read_text().replace('127.0.0.1', addr)
                (Path(tmp)/'local.sh').write_text(local)
                proc = subprocess.run(['bash', '-euc', 'source ./config.sh; '
                    '[[ $MEMGUARD_GIB == 5 && $MEMGUARD_HARD_GIB == 2 && $PARALLEL == 4 '
                    '&& $CONTEXT == 524288 && $PREFILL_LATENCY == 0 ]]'],
                    cwd=tmp, env=dict(os.environ, PREFILL_LATENCY='0', CONTEXT='524288'), capture_output=True)
                self.assertEqual(proc.returncode == 0, valid, proc.stderr)

    def test_capacity_profiles(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            for name in ('config.sh', 'run-rank.sh'):
                shutil.copy(ROOT/name, tmp)
            shutil.copy(ROOT/'local.sh.example', Path(tmp)/'local.sh')
            for ctx, floor in [('524288', 109), ('622592', 117), ('1048576', None), ('0', None)]:
                env = dict(os.environ, CONTEXT=ctx, PREFILL_LATENCY='0')
                proc = subprocess.run(['bash', '-euc', 'source ./config.sh; echo "$MIN_AVAILABLE_GIB"'],
                                      cwd=tmp, env=env, capture_output=True, text=True)
                self.assertEqual(proc.returncode == 0, floor is not None)
                if floor:
                    self.assertEqual(proc.stdout.strip(), str(floor))
                    rank = subprocess.run(['bash', './run-rank.sh', '0', str(floor-1)],
                                          cwd=tmp, env=env, capture_output=True, text=True)
                    self.assertNotEqual(rank.returncode, 0)
                    self.assertIn(f'needs at least {floor} GiB', rank.stderr)

    def test_larger_health(self):
        status = dict(status='ok', warming=False, model=bench.MODEL,
                      lanes=4, context_length=622592, pool_tokens=2490368)
        for ctx, pool, valid in [(622592, 2490368, True), (524288, 2490368, False),
                                 (622592, 2097152, False)]:
            p = subprocess.run(['python3', ROOT/'tools/health.py', '--context', str(ctx)],
                               input=json.dumps(status | dict(pool_tokens=pool)), text=True, capture_output=True)
            self.assertEqual(p.returncode == 0, valid)

    def test_context_probe(self):
        health = dict(model=bench.MODEL, context_length=622592, pool_tokens=2490368,
                      lanes=4, requests_running=0, requests_waiting=0, warming=False)
        stream = dict(choices=[dict(delta=dict(content=', '.join(check_context.CODES)),
                                    finish_reason='stop')], usage=dict(prompt_tokens=617475))
        sse = f'data: {json.dumps(stream)}\n\ndata: [DONE]\n'.encode()
        for cached, hits, valid in [(False, 0, True), (True, 617475, True),
                                    (False, 1, False), (True, 617474, False)]:
            responses = [io.BytesIO(json.dumps(health).encode()), io.BytesIO(sse)]
            counters = [dict(requests_started_total=0, prompt_tokens_cached_total=0),
                        dict(requests_started_total=1, prompt_tokens_cached_total=hits)]
            with patch.object(check_context.HTTP, 'open', side_effect=responses), \
                    patch.object(check_context, 'metrics', side_effect=counters), \
                    patch('builtins.print'):
                if valid:
                    check_context.check('http://localhost', 'probe', cached)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'cached tokens'):
                        check_context.check('http://localhost', 'probe', cached)

    def test_distinct_prompts(self):
        self.assertEqual(len({bench.prompt(i, True, 203601) for i in range(4)}), 4)


if __name__ == '__main__':
    unittest.main()

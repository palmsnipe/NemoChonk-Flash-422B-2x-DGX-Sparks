"""Run local packaging checks without GPUs, weights, or network access."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import bench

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
                    cwd=tmp, env=dict(os.environ, PREFILL_LATENCY='0'), capture_output=True)
                self.assertEqual(proc.returncode == 0, valid, proc.stderr)

    def test_distinct_prompts(self):
        self.assertEqual(len({bench.prompt(i, True, 203601) for i in range(4)}), 4)


if __name__ == '__main__':
    unittest.main()

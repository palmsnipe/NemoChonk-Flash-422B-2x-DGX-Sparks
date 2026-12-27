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
import check_recurrent
import compare_p25
import p25_events
import soak
import verify_projections

ROOT = Path(__file__).resolve().parents[1]


class RecipeTests(unittest.TestCase):
    def test_q45_dispatch_build_defaults(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            shutil.copy(ROOT/'config.sh', root)
            shutil.copy(ROOT/'q45/profile.sh', root)
            shutil.copy(ROOT/'q45/dispatch.sh', root)
            base = (ROOT/'local.sh.example').read_text()
            eight = 'Q45_VISION=1\nQ45_SLOTS=8\nQ45_CONTEXT=524288\n'
            tuned = eight + 'Q45_IDLE=1\nQ45_DYNAMIC=1\nQ45_CHUNK=7168\n'

            def resolve(settings, **env):
                (root/'local.sh').write_text(base + '\n' + settings)
                return subprocess.run(
                    ['bash', '-euc', 'source profile.sh; source dispatch.sh; echo "$Q45_TRAFFIC"'],
                    cwd=root, env=dict(PATH=os.environ['PATH'], HOME=os.environ['HOME'], **env),
                    capture_output=True, text=True)

            self.assertEqual(resolve(tuned).stdout.strip(), '1')
            for settings in ('', eight, eight + 'Q45_CONTEXT=393216\n',
                             tuned + 'Q45_REPLAY=49\n', tuned + 'Q45_TRIAL=2\n',
                             tuned + 'Q45_TRAFFIC=0\n'):
                self.assertEqual(resolve(settings).stdout.strip(), '0', settings)
            self.assertEqual(resolve(tuned, Q45_TRAFFIC='0').stdout.strip(), '0')
            self.assertEqual(resolve(tuned, Q45_W2='1').stdout.strip(), '0')
            self.assertEqual(resolve(eight, Q45_TRAFFIC='1').stdout.strip(), '1')
            for env in (dict(Q45_W2='1', Q45_TRAFFIC='1'), dict(Q45_TRAFFIC='2'), dict(Q45_W2='bad')):
                self.assertNotEqual(resolve(tuned, **env).returncode, 0)

    def test_documented_q45_profile(self):
        """Uncommenting the example should select the advertised build and guards."""
        example = (ROOT/'local.sh.example').read_text()
        block = next(part.split('```')[0] for part in (ROOT/'README.md').read_text().split('```bash\n')
                     if 'Q45_SLOTS=8' in part.split('```')[0])
        commented = ''.join('# ' + line for line in block.splitlines(keepends=True))
        self.assertIn(commented, example)
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            for path in ('config.sh', 'q45/profile.sh', 'q45/dispatch.sh'):
                shutil.copy(ROOT/path, root)
            (root/'local.sh').write_text(example.replace(commented, block))
            output = subprocess.check_output([
                'bash', '-euc', 'source profile.sh; source dispatch.sh; '
                'echo "$PARALLEL $CONTEXT $((PARALLEL * CONTEXT)) $Q45_VISION $Q45_CACHE_MIB '
                '$Q45_CHUNK $Q45_IDLE $Q45_DYNAMIC $Q45_PERSIST $Q45_LONG_MODE $Q45_TRIAL '
                '$Q45_REPLAY $Q45_TRAFFIC $MIN_AVAILABLE_GIB $MEMGUARD_GIB $MEMGUARD_HARD_GIB"'
            ], cwd=root, env=dict(PATH=os.environ['PATH'], HOME=os.environ['HOME']), text=True)
            self.assertEqual(output.strip(), '8 524288 4194304 1 2048 7168 1 1 0 1 34 51 1 117 5 2')

    def test_q45_serving(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            shutil.copy(ROOT/'config.sh', root)
            shutil.copy(ROOT/'q45/profile.sh', root)
            example = (ROOT/'local.sh.example').read_text()
            tuned = 'Q45_VISION=1\nQ45_SLOTS=8\nQ45_CONTEXT=524288\nQ45_IDLE=1\nQ45_DYNAMIC=1\nQ45_CHUNK=7168\n'

            def resolve(profile, **env):
                (root/'local.sh').write_text(example + '\n' + profile)
                return subprocess.run(
                    ['bash', '-euc', 'source profile.sh; echo "$Q45_SERVING"'],
                    cwd=root, env=dict(PATH=os.environ['PATH'], HOME=os.environ['HOME'], **env),
                    capture_output=True, text=True)

            self.assertEqual(resolve('').stdout.strip(), '0')
            self.assertEqual(resolve(tuned).stdout.strip(), '9')
            self.assertNotEqual(resolve('', Q45_SERVING='9').returncode, 0)
            for mask in ('0', '1', '4', '5', '8', '9', '12', '13', 'bench'):
                self.assertEqual(resolve(tuned, Q45_SERVING=mask).stdout.strip(), mask)
            for mask in ('2', '3', '6', '7', '10', '11', '14', '15', '16', 'bad'):
                self.assertNotEqual(resolve(tuned, Q45_SERVING=mask).returncode, 0)
            self.assertNotEqual(resolve(tuned, Q45_SERVING='13', Q45_REPLAY='0').returncode, 0)

    def test_eight_profiles(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            shutil.copy(ROOT/'config.sh', root)
            shutil.copy(ROOT/'local.sh.example', root/'local.sh')
            shutil.copy(ROOT/'q45/profile.sh', root)
            base = (root/'local.sh').read_text()
            def inspect(ctx, slots=8, vision=1, cache=2048, persist=0, opts="", replay_only=False):
                (root/'local.sh').write_text(base + f'\nQ45_VISION={vision}\nQ45_CACHE_MIB={cache}\n'
                                             f'Q45_CONTEXT={ctx}\nQ45_PERSIST={persist}\nQ45_SLOTS={slots}\n{opts}\n')
                return subprocess.run(['bash', '-euc', 'source profile.sh; source profile.sh; '
                    + ('echo "$Q45_REPLAY"' if replay_only else 'echo "$PARALLEL $CONTEXT $MIN_AVAILABLE_GIB $MEMGUARD_GIB $MEMGUARD_HARD_GIB $Q45_LONG_MODE $Q45_TRIAL"')],
                    cwd=root, env=dict(PATH=os.environ['PATH'], HOME=os.environ['HOME']),
                    capture_output=True, text=True)
            self.assertEqual(inspect(1048576, 4, vision=0).stdout.strip(), '4 1048576 117 5 2 0 0')
            self.assertEqual(inspect(1048576, 4).stdout.strip(), '4 1048576 117 5 2 0 0')
            self.assertEqual(inspect(393216).stdout.strip(), '8 393216 117 5 2 0 0')
            self.assertEqual(inspect(524288).stdout.strip(), '8 524288 117 5 2 1 0')
            self.assertEqual(inspect(524288, persist=1).stdout.strip(), '8 524288 117 5 2 1 0')
            tuned = "Q45_IDLE=1\nQ45_DYNAMIC=1\nQ45_CHUNK=7168"
            self.assertEqual(inspect(524288, opts=tuned).stdout.strip(), '8 524288 117 5 2 1 34')
            for mode in range(4):
                active = inspect(524288, opts=f'{tuned}\nQ45_LONG_MODE={mode}')
                self.assertEqual(active.stdout.strip(), f'8 524288 117 5 2 {mode} {34 if mode == 1 else 0}', active.stderr)
            self.assertEqual(inspect(524288, opts=tuned, replay_only=True).stdout.strip(), '51')
            self.assertEqual(inspect(524288, replay_only=True).stdout.strip(), '0')
            for replay in (0, 1, 3, 7, 11, 17, 49, 51, 113, 177):
                active = inspect(524288, opts=f'{tuned}\nQ45_REPLAY={replay}', replay_only=True)
                self.assertEqual(active.stdout.strip(), str(replay))
                self.assertEqual(active.returncode, 0, active.stderr)
            for bad in ('2', '33', '64', '81', '99', '128', '176', '241', '177\nQ45_TRIAL=66', '03', 'bad', '1\nQ45_TRIAL=66'):
                self.assertNotEqual(inspect(524288, opts=f'{tuned}\nQ45_REPLAY={bad}').returncode, 0)
            for bits in (*range(8), 10, 18, 34, 66):
                active = inspect(524288, opts=f'{tuned}\nQ45_TRIAL={bits}')
                self.assertEqual(active.stdout.strip(), f'8 524288 117 5 2 1 {bits}', active.stderr)
            for opts in ('Q45_DYNAMIC=1', 'Q45_IDLE=1\nQ45_CHUNK=7168',
                         'Q45_IDLE=1\nQ45_DYNAMIC=1\nQ45_CHUNK=6144'):
                self.assertEqual(inspect(524288, opts=opts).stdout.strip(), '8 524288 117 5 2 1 0')
            for r in (inspect(524288, opts='Q45_DYNAMIC=1\nQ45_TRIAL=34'),
                      inspect(524288, opts=tuned+'\nQ45_TRIAL=98'),
                      inspect(524288, opts=tuned+'\nQ45_TRIAL=8'),
                      inspect(524288, opts=tuned+'\nQ45_TRIAL=2\nQ45_LONG_MODE=0'),
                      inspect(1048576, 4, opts='Q45_TRIAL=2'), inspect(393216, opts='Q45_TRIAL=2'),
                      inspect(524288, opts='Q45_LONG_MODE=4'), inspect(524288, opts='Q45_LONG_MODE=-1'),
                      inspect(393216, opts='Q45_LONG_MODE=1'), inspect(1048576, 4, opts='Q45_LONG_MODE=2'),
                      inspect(524288, opts=tuned, persist=1), inspect(393216, opts=tuned),
                      inspect(524288, opts='Q45_CHUNK=7168'), inspect(524288, opts='Q45_IDLE=2'),
                      inspect(524288, opts='Q45_DYNAMIC=2'), inspect(524288, persist=1, opts='Q45_IDLE=0'),
                      inspect(524288, persist=2), inspect(393216, persist=1),
                      inspect(1048576, 4, persist=1), inspect(1048576), inspect(524288, 6), inspect(393216, vision=0),
                      inspect(524288, cache=1024), inspect(524288, 4)):
                self.assertNotEqual(r.returncode, 0)

    def test_eight_health(self):
        for ctx in (393216, 524288):
            status = dict(status='ok', warming=False, model=bench.MODEL,
                          lanes=8, context_length=ctx, pool_tokens=8 * ctx)
            bench.validate(status, ctx, slots=8)
            with self.assertRaises(RuntimeError):
                bench.validate(status, ctx)
            with self.assertRaises(RuntimeError):
                bench.validate(status | dict(pool_tokens=4 * ctx), ctx, slots=8)
            with self.assertRaises(RuntimeError):
                bench.validate(status | dict(context_length=1048576, pool_tokens=8388608), slots=8)

    def test_scripts(self):
        for script in [*ROOT.glob('*.sh'), *(ROOT/'q45').rglob('*.sh')]:
            subprocess.run(['bash', '-n', str(script)], check=True)

    def test_default_and_installed_engines(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            shutil.copy(ROOT/'config.sh', root)
            shutil.copy(ROOT/'local.sh.example', root/'local.sh')
            (root/'runtime').mkdir()
            marker = root/'runtime/ENGINE'
            def inspect(**kwargs):
                return subprocess.run(['bash', '-euc', 'source config.sh; '
                    'echo "$ENGINE $KV_SHARD $CONTEXT $PARALLEL $PREFILL_STAGE $GROUP_KV '
                    '$PROJECTION_CACHE_MIB $MIN_AVAILABLE_GIB $MEMGUARD_GIB $MEMGUARD_HARD_GIB"'],
                    cwd=root, env=dict(PATH=os.environ['PATH'], HOME=os.environ['HOME'], **kwargs),
                    capture_output=True, text=True)
            q45 = 'q45 1 1048576 4 1 1 2048 117 5 2'
            self.assertEqual(inspect().stdout.strip(), q45)
            for invalid in (dict(PROFILE='standard'), dict(KV_SHARD='0'), dict(GROUP_KV='0'),
                            dict(PREFILL_STAGE='0'), dict(CONTEXT='524288')):
                self.assertNotEqual(inspect(**invalid).returncode, 0)
            marker.write_text('p25')
            self.assertEqual(inspect().stdout.strip(), 'p25 0 524288 4 0 0 1024 109 5 2')
            self.assertNotEqual(inspect(ENGINE='q45').returncode, 0)
            marker.write_text('q45')
            self.assertEqual(inspect().stdout.strip(), q45)
            self.assertNotEqual(inspect(ENGINE='p25').returncode, 0)
            marker.write_text('unexpected')
            self.assertNotEqual(inspect().returncode, 0)

    def test_separate_q45_installation(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            for file in ('config.sh', 'q45.sh', 'start.sh', 'check.sh', 'stop.sh'):
                shutil.copy(ROOT/file, root/file)
            (root/'q45').mkdir()
            shutil.copy(ROOT/'q45/profile.sh', root/'q45/profile.sh')
            (root/'runtime').mkdir()
            (root/'runtime/ENGINE').write_text('p25')
            target = root/'separate'
            (target/'runtime').mkdir(parents=True)
            (target/'runtime/q45.sha256').write_text('fixture')
            script = target/'q45.sh'
            script.write_text('#!/bin/bash\n[[ -z ${Q45_LONG_MODE+x} && -z ${Q45_TRIAL+x} ]] || exit 1\necho "forwarded $1"\n')
            script.chmod(0o755)
            (root/'local.sh').write_text((ROOT/'local.sh.example').read_text() +
                                         f'Q45_DEPLOYMENT="{target}"\n')
            env = dict(PATH=os.environ['PATH'], HOME=os.environ['HOME'])
            for command in ('start', 'check', 'stop'):
                result = subprocess.check_output(['bash', command+'.sh'], cwd=root, env=env, text=True)
                self.assertEqual(result.strip(), 'forwarded '+command)
            cmd = ['bash','-euc','source config.sh; echo "$ENGINE"']
            self.assertEqual(subprocess.check_output(cmd, cwd=root, env=env | dict(ENGINE='p25'),
                                                     text=True).strip(), 'p25')
            (target/'runtime/q45.sha256').unlink()
            self.assertNotEqual(subprocess.run(cmd, cwd=root, env=env, capture_output=True).returncode, 0)

    def test_default_entry_points(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            root = Path(tmp)
            (root/'q45').mkdir()
            shutil.copy(ROOT/'config.sh', root)
            shutil.copy(ROOT/'local.sh.example', root/'local.sh')
            for name in ('q45.sh', 'q45/build.sh', 'q45/prepare.sh'):
                stub = root/name
                stub.write_text('#!/bin/bash\necho "$ENGINE $0 $*"\n')
                stub.chmod(0o755)
            for task in ('build','prepare','start','check','stop'):
                shutil.copy(ROOT/(task+'.sh'), root)
                result = subprocess.check_output(['bash', task+'.sh'], cwd=root, text=True,
                    env=dict(PATH=os.environ['PATH'], HOME=os.environ['HOME']))
                expected = f'q45/{task}.sh' if task in ('build', 'prepare') else f'q45.sh {task}'
                self.assertTrue(result.strip().startswith('q45 '))
                self.assertTrue(result.strip().endswith(expected), result)

    def test_frozen_series(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = ROOT/'patches/p25'
            work = Path(tmp)/'patches/p25'
            shutil.copytree(src, work)
            def select():
                return subprocess.run(
                    ['bash', '-euc', 'source "$1"; printf "%s\\n" "${patch_list[@]}"',
                     'bash', str(ROOT/'tools/p25-patches.sh')],
                    cwd=tmp, capture_output=True, text=True)

            patches = sorted(work.glob('*.patch'))
            self.assertEqual([p.name[:4] for p in patches], [f'{n:04d}' for n in range(1, 22)])
            selected = select()
            self.assertEqual(selected.returncode, 0, selected.stderr)
            self.assertEqual([Path(p).resolve() for p in selected.stdout.splitlines()],
                             [p.resolve() for p in patches])
            extra = work/'0022-untracked.patch'
            extra.touch()
            self.assertNotEqual(select().returncode, 0)
            extra.unlink()
            patches[0].write_bytes(b'changed')
            self.assertNotEqual(select().returncode, 0)
            patches[0].unlink()
            self.assertNotEqual(select().returncode, 0)

    def test_engine_profiles(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            shutil.copy(ROOT/'config.sh', tmp)
            shutil.copy(ROOT/'local.sh.example', Path(tmp)/'local.sh')
            for engine, spec, expected in [('p24','0',None), ('p25','1','1'),
                                           ('p25','0','1'), ('p25','2',None), ('bogus','1',None)]:
                env = dict(os.environ, ENGINE=engine, SAMPLED_TOPP_SPEC=spec, CONTEXT='1048576',
                           KV_SHARD='1', PREFILL_STAGE='1')
                proc = subprocess.run(['bash','-euc','source ./config.sh; '
                    'echo "$PREFILL_CACHE $PARALLEL $CONTEXT $MEMGUARD_GIB $MEMGUARD_HARD_GIB $MIN_AVAILABLE_GIB"'],
                    cwd=tmp, env=env, capture_output=True, text=True)
                if expected is None:
                    self.assertNotEqual(proc.returncode, 0)
                else:
                    self.assertEqual(proc.stdout.strip(), f'{expected} 4 1048576 5 2 117')

    def test_p25_controls(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            shutil.copy(ROOT/'config.sh', tmp)
            shutil.copy(ROOT/'local.sh.example', Path(tmp)/'local.sh')
            env = dict(HOME=os.environ['HOME'], PATH=os.environ['PATH'], ENGINE='p25', PROFILE='max-context')
            for options, expected in [
                ({}, '1 1 0'),
                (dict(PROFILE='standard'), '1 0 0'),
                (dict(BATCH_VERIFY='0', GROUP_KV='0', P25_PROFILE='1'), '0 0 1'),
                (dict(PROFILE='standard', GROUP_KV='1'), None),
                (dict(PREFILL_STAGE='0', GROUP_KV='1'), None),
                (dict(BATCH_VERIFY='true'), None),
                (dict(GROUP_KV='2'), None),
                (dict(P25_PROFILE='yes'), None),
            ]:
                with self.subTest(options=options):
                    proc = subprocess.run(['bash', '-euc', 'source ./config.sh; '
                        'echo "$BATCH_VERIFY $GROUP_KV $P25_PROFILE"'],
                        cwd=tmp, env=env | options, text=True, capture_output=True)
                    if expected is None:
                        self.assertNotEqual(proc.returncode, 0)
                    else:
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        self.assertEqual(proc.stdout.strip(), expected)

    def test_retired_options(self):
        defaults = dict(K5_COLUMNS='0', BLACKWELL_TRIAL='off', NET_CHANNELS='auto',
                        PROJECTION_PIPELINE='0', TRACE_TARGET='0', PACKET_PIPELINE='0',
                        EXPERT_PIPELINE='0', ADAPTIVE_SHARED='0', SPEC_POLICY='0')
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            shutil.copy(ROOT/'config.sh', tmp)
            shutil.copy(ROOT/'local.sh.example', Path(tmp)/'local.sh')
            env = dict(PATH=os.environ['PATH'], HOME=os.environ['HOME'], **defaults)
            cmd = ['bash', '-euc', 'source ./config.sh']
            subprocess.run(cmd, cwd=tmp, env=env, check=True)
            for name in defaults:
                with self.subTest(option=name):
                    value = {'BLACKWELL_TRIAL':'adaptive', 'NET_CHANNELS':'8'}.get(name, '1')
                    result = subprocess.run(cmd, cwd=tmp, env=env | {name:value},
                                            capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(name, result.stderr)

    def test_quality_only(self):
        from types import SimpleNamespace
        from hashlib import sha256
        health = dict(status='ok', warming=False, model='NemoChonk-Flash-422B-A24B-Preview',
                      context_length=1048576, pool_tokens=4194304, lanes=4,
                      requests_running=0, requests_waiting=0)
        suite = SimpleNamespace(health=lambda base: health)
        quality = SimpleNamespace(tasks=[('example', 'prompt', 'test')],
                                  run=lambda prompt, think: 'test', grade=lambda a, b: a == b)
        with patch('sys.argv', ['compare_p25.py', '.', '--quality-only']), \
                patch.object(compare_p25, 'load', side_effect=[suite, quality]), \
                patch('sys.stdout', new_callable=io.StringIO) as output:
            compare_p25.main()
        self.assertEqual(json.loads(output.getvalue()), dict(case='example', ok=True,
                         digest=sha256(b'test').hexdigest()))

    def test_greedy_comparison(self):
        from types import SimpleNamespace
        from hashlib import sha256
        from unittest.mock import Mock
        opts = SimpleNamespace(report=False, long=False, seed=1, tokens=2, stress=False,
                               nucleus=False, base='http://localhost', greedy=True)
        events = [b'data: {"choices":[{"delta":{"content":"a"}}]}',
                  b'data: {"choices":[{"delta":{"content":"b"},"finish_reason":"length"}],'
                  b'"usage":{"completion_tokens":2,"prompt_tokens":10}}', b'data: [DONE]']
        with patch.object(bench.HTTP, 'open') as request:
            request.return_value.__enter__.return_value = events
            result = bench.stream(opts, 0, Mock())
            body = json.loads(request.call_args.args[0].data)
            self.assertEqual(body['temperature'], 0)
            self.assertFalse(body['enable_thinking'])
            self.assertEqual(result['reply_sha256'], sha256(b'ab').hexdigest())
            del opts.greedy
            self.assertNotIn('reply_sha256', bench.stream(opts, 0, Mock()))
            self.assertNotIn('seed', json.loads(request.call_args.args[0].data))
            opts.sample_seed = 0
            opts.nucleus = True
            events[0] = events[0].replace(b'"content"', b'"reasoning_content"')
            result = bench.stream(opts, 2, Mock())
            body = json.loads(request.call_args.args[0].data)
            self.assertEqual(body['seed'], 2)
            self.assertEqual(body['top_p'], .95)
            self.assertEqual(result['reply_sha256'], sha256(b'ab').hexdigest())

    def test_projection_launch_sizes(self):
        from unittest.mock import Mock
        gpu = object.__new__(verify_projections.Cuda)
        small = 'tf_ml5_exl3_linear_sk_k5'
        wide = 'tf_ml5_exl3_linear_sk16_k5'
        for kernel, grid, legacy, expected in [
            (small, (88, 1), False, 256),
            (wide, (12, 4), False, 512),
            (wide, (13, 4), False, 128),
            (small, (12, 4), True, 128),
            (wide, (12, 4), True, 128),
            ('tf_ml5_exl3_linear_sk_k3', (12, 4), False, 128),
        ]:
            with self.subTest(kernel=kernel, grid=grid, legacy=legacy):
                gpu.lib = Mock()
                gpu.lib.cuModuleGetFunction.side_effect = [500, 0] if legacy else [0]
                gpu.lib.cuLaunchKernel.return_value = 0
                gpu.kernel(None, kernel, grid, 128, verify_projections.I(1))()
                symbol = gpu.lib.cuModuleGetFunction.call_args.args[-1].decode()
                self.assertEqual(symbol, kernel if expected == 128 else f'{kernel}_t{expected}')
                self.assertEqual(gpu.lib.cuLaunchKernel.call_args.args[4], expected)
        gpu.lib.cuModuleGetFunction.side_effect = [1]
        with self.assertRaises(RuntimeError):
            gpu.kernel(None, small, (12, 4), 128)

    def test_p25_events(self):
        pref = '[PREFILL_PROF_EV r=0 off={} B=10 spans=1 drop=0] total=2.2ms stage=0.2'
        rounds = '[MTP_EV r=0 n=4 depth=2] draft=8 target=90 verify={}'
        lines = [pref.format(0), pref.format(10), rounds.format(1), rounds.format(2)]
        report = p25_events.summarize(lines, 20)
        self.assertEqual(report['prefill_ms']['stage'], 0.4)
        self.assertEqual(report['sampled_rounds'][0]['median_ms']['verify'], 1.5)
        for bad in [[], lines * 2, [pref.format(0), pref.format(11)],
                    lines + [lines[0].replace('r=0', 'r=1')],
                    lines + [lines[0].replace('drop=0', 'drop=1')]]:
            with self.assertRaises(ValueError):
                p25_events.summarize(bad, 20)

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
                    cwd=tmp, env=dict(os.environ, ENGINE='p25', KV_SHARD='0', PREFILL_STAGE='0', PREFILL_LATENCY='0', CONTEXT='524288'), capture_output=True)
                self.assertEqual(proc.returncode == 0, valid, proc.stderr)

    def test_saved_profile_and_overrides(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            shutil.copy(ROOT/'config.sh', tmp)
            config = (ROOT/'local.sh.example').read_text().replace('# PROFILE=', 'PROFILE=')
            (Path(tmp)/'local.sh').write_text(config)
            env = {'PATH': os.environ['PATH'], 'HOME': os.environ['HOME'], 'ENGINE': 'p25'}
            cases = [
                ({}, '1 1048576 1 117 1 1024'),
                (dict(PROFILE='standard'), '0 524288 0 109 0 1024'),
                (dict(PROFILE='performance'), '1 524288 1 117 1 2048'),
                (dict(PROFILE='max-context', PROJECTION_CACHE_MIB='1536'), '1 1048576 1 117 1 1536'),
                (dict(PROFILE='max-context', PROJECTION_CACHE_MIB='2048'), '1 1048576 1 117 1 2048'),
                (dict(PROFILE='performance', PREFILL_STAGE='0', PROJECTION_CACHE_MIB='1024'), '1 524288 1 117 0 1024'),
                (dict(PROFILE='performance', PROJECTION_CACHE_MIB='6144'), '1 524288 1 117 1 6144'),
                (dict(PROFILE='standard', PROJECTION_CACHE_MIB='6144'), None),
                (dict(PROFILE='max-context', PROJECTION_CACHE_MIB='6144'), None),
                (dict(PROFILE='mistyped'), None),
                (dict(MTP_SINGLE_GRAPH='1'), None),
                (dict(PROFILE='standard', PREFILL_STAGE='1'), None),
            ]
            for value in ('', '1.5', '-1', '0', '1025', '1024 ', '3072', '1+1'):
                cases.append((dict(PROJECTION_CACHE_MIB=value), None))
            for settings, expected in cases:
                with self.subTest(settings=settings):
                    proc = subprocess.run(['bash', '-euc', 'source ./config.sh; '
                        '[[ $PARALLEL == 4 && $MEMGUARD_GIB == 5 && $MEMGUARD_HARD_GIB == 2 ]]; '
                        'echo "$KV_SHARD $CONTEXT $PREFILL_LATENCY $MIN_AVAILABLE_GIB $PREFILL_STAGE $PROJECTION_CACHE_MIB"'],
                        cwd=tmp, env=env | settings, text=True, capture_output=True)
                    if expected is None:
                        self.assertNotEqual(proc.returncode, 0)
                    else:
                        self.assertEqual(proc.returncode, 0, proc.stderr)
                        self.assertEqual(proc.stdout.strip(), expected)

    def test_prefill_stage(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            shutil.copy(ROOT/'config.sh', tmp)
            shutil.copy(ROOT/'local.sh.example', Path(tmp)/'local.sh')
            for stage, shard, valid in [('1','0',False), ('2','1',False), ('0','1',True), ('1','1',True)]:
                env = dict(os.environ, ENGINE='p25', KV_SHARD=shard, PREFILL_STAGE=stage, CONTEXT='524288')
                proc = subprocess.run(['bash', '-euc', 'source ./config.sh; '
                    '[[ "$PREFILL_STAGE" != 1 || "$MIN_AVAILABLE_GIB" == 117 ]]'],
                    cwd=tmp, env=env, capture_output=True)
                self.assertEqual(proc.returncode == 0, valid, proc.stderr)

    def test_capacity_profiles(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            for name in ('config.sh', 'run-rank.sh'):
                shutil.copy(ROOT/name, tmp)
            shutil.copy(ROOT/'local.sh.example', Path(tmp)/'local.sh')
            profiles = [('0','524288',109), ('0','622592',117), ('0','1048576',None),
                        ('0','0',None), ('1','1048576',117), ('1','524288',117),
                        ('1','622592',117), ('2','1048576',None), ('1','2097152',None)]
            for shard, ctx, floor in profiles:
                env = dict(os.environ, ENGINE='p25', KV_SHARD=shard, PREFILL_STAGE='0', CONTEXT=ctx, PREFILL_LATENCY='0')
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

    def test_sharded_health(self):
        status = dict(status='ok', warming=False, model=bench.MODEL,
                      lanes=4, context_length=1048576, pool_tokens=4194304)
        for changes in ({}, {'pool_tokens': 2097152}, {'lanes': 2}, {'context_length': 524288}):
            proc = subprocess.run(['python3', ROOT/'tools/health.py', '--context', '1048576'],
                                  input=json.dumps(status | changes), text=True, capture_output=True)
            self.assertEqual(proc.returncode == 0, not changes)

    def test_benchmark_requires_idle(self):
        status = dict(status='ok', warming=False, model=bench.MODEL, lanes=4,
                      context_length=1048576, pool_tokens=4194304,
                      requests_running=0, requests_waiting=0)
        bench.validate(status, idle=True)
        for field in ('requests_running', 'requests_waiting'):
            with self.assertRaisesRegex(RuntimeError, 'idle'):
                bench.validate(status | {field: 1}, idle=True)
        with self.assertRaisesRegex(RuntimeError, 'capacity'):
            bench.validate(status, 524288, idle=True)

    def test_medium_probe(self):
        prompt = check_context.ledger(49191, 32768)
        self.assertTrue(prompt.startswith('49191 ledger\n'))
        self.assertEqual(prompt, check_context.ledger(49191, 32768))
        self.assertNotEqual(prompt, check_context.ledger(49192, 32768))
        for code in check_context.CODES:
            self.assertEqual(prompt.count(code), 1)

    def test_context_probe(self):
        health = dict(status="ok", model=bench.MODEL, context_length=622592, pool_tokens=2490368,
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

    def test_recurrent_branch(self):
        for hits, correct, valid in ((264192, True, True), (61440, True, False),
                                     (276480, True, False), (264192, False, False)):
            result = dict(prompt_tokens=276555, reused=hits, ttft_s=0.1, correct=correct)
            with patch.object(check_recurrent, 'retrieve', return_value=result) as fetch, \
                    patch('builtins.print'):
                args = ('http://localhost', 'probe', ('alpha', 'beta', 'gamma'), 'edit')
                if valid:
                    check_recurrent.branch(*args)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'branch'):
                        check_recurrent.branch(*args)
                fetch.assert_called_once_with(args[0], args[1], 1048576, args[2])

    def test_ledger_sizes(self):
        for ctx in bench.CONTEXTS:
            approximate = check_context.ENTRIES[ctx]*90+75
            self.assertLess(approximate+72+128, ctx)
            self.assertGreater(approximate, 0.98*ctx)
        self.assertEqual(90*check_context.ENTRIES[131072]+75, 131025)
        self.assertEqual(90*check_context.ENTRIES[262144]+75, 262155)
        self.assertEqual(90*check_context.ENTRIES[check_recurrent.SIZE]+75, 276555)

    def test_soak_rejects_evictions(self):
        miss = dict(prompt_tokens_total=28000)
        soak.check_reuse(0, miss)
        soak.check_reuse(1, miss | dict(prompt_tokens_cached_total=27904))
        for hits in (0, 21600):
            with self.assertRaisesRegex(RuntimeError, 'prefix reuse'):
                soak.check_reuse(1, miss | dict(prompt_tokens_cached_total=hits))

    def test_distinct_prompts(self):
        self.assertEqual(len({bench.report(i) for i in range(4)}), 4)
        self.assertEqual(len({bench.prompt(i, True, 203601) for i in range(4)}), 4)


if __name__ == '__main__':
    unittest.main()

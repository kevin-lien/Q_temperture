"""roadmap_fix300 S4 tests: fairness audit and the local report (synthetic runs, no GPU, no W&B).

    python -m repro.test_fix300
"""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from repro.audit_fairness import audit

METHODS = ('sprede', 'rlpd', 'qfilter', 'td3', 'awac_r')


def fake_root(root, seeds, sha='abc', drop=None, status='completed', every=5000, end=1000000):
    rng = np.random.default_rng(0)
    for i, method in enumerate(METHODS):
        for seed in seeds:
            d = Path(root) / '{}-seed{}'.format(method, seed)
            d.mkdir(parents=True)
            rows = []
            for step in range(every, end + 1, every):
                if drop == (method, seed, step):
                    continue
                value = min(1.0, max(0.0, step / end - 0.1 * i + 0.02 * rng.standard_normal()))
                rows.append(json.dumps({'train_env_steps': step, 'eval/success_rate': round(value, 3)}))
            (d / 'metrics.jsonl').write_text('\n'.join(rows) + '\n')
            (d / 'run.json').write_text(json.dumps({'status': status, 'config_sha256': sha}))


def report(*args):
    return subprocess.run([sys.executable, '-m', 'repro.report_fix300', *args], capture_output=True, text=True)


class Fix300(unittest.TestCase):
    def test_01_fair_configs_pass_audit(self):
        for path in ('configs/fetchpush-fair.yaml', 'configs/fetchpush-fair-serial.yaml'):
            self.assertEqual(audit(path)['status'], 'PASS', path)

    def test_02_curve_fitting_variants_fail_audit(self):
        """The retired fix200 S5 / UTD-20 variants, rebuilt in memory, must fail the audit."""
        def gamma(c):
            c['methods']['rlpd']['target']['gamma'] = 0.98
        def two_layers(c):
            c['methods']['rlpd']['network'].update(actor_hidden_dims=[256, 256], critic_hidden_dims=[256, 256])
        def no_warmup(c):
            c['methods']['rlpd']['exploration']['random_warmup'] = False
        def utd20_per_step(c):
            c['methods']['rlpd']['schedule'].update(mode='per_env_step', warmup_unit='train_env_steps',
                                                    warmup_threshold=5000)
        base = yaml.safe_load(Path('configs/fetchpush-fair.yaml').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            for edit in (gamma, two_layers, no_warmup, utd20_per_step):
                c = copy.deepcopy(base)
                edit(c)
                path = Path(tmp) / (edit.__name__ + '.yaml')
                path.write_text(yaml.safe_dump(c, sort_keys=False))
                self.assertEqual(audit(path)['status'], 'FAIL', edit.__name__)

    def test_03_five_seeds_over_two_roots(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root(tmp + '/a', [0, 1, 2])
            fake_root(tmp + '/b', [3, 4])
            out = report('--run-root', tmp + '/a', '--run-root', tmp + '/b', '--label', 't', '--out', tmp)
            self.assertEqual(out.returncode, 0, out.stderr)
            summary = json.loads((Path(tmp) / 'report-t' / 'summary.json').read_text())
            self.assertTrue(summary['complete'])
            ep = summary['methods']['rlpd']['endpoint_raw']
            self.assertEqual(ep['n'], 5)
            values = np.array(ep['values'])
            self.assertAlmostEqual(ep['sd_ddof1'], float(values.std(ddof=1)), places=9)
            for name in ('fig1_fetchpush.png', 'fig1_fetchpush.pdf', 'fig1_vs_paper.png', 'per_seed.png',
                         'table1.md', 'table1.csv', 'table1.tex', 'curves_raw.csv', 'curves_mean_sd.csv'):
                self.assertTrue((Path(tmp) / 'report-t' / name).exists(), name)
            raw_rows = (Path(tmp) / 'report-t' / 'curves_raw.csv').read_text().strip().splitlines()
            self.assertEqual(len(raw_rows) - 1, 5 * 5 * 200)

    def test_04_missing_point_or_seed_or_mixed_sha_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root(tmp + '/a', [0, 1, 2, 3, 4], drop=('td3', 2, 500000))
            self.assertNotEqual(report('--run-root', tmp + '/a', '--label', 't', '--out', tmp).returncode, 0)
            self.assertEqual(report('--run-root', tmp + '/a', '--label', 't', '--out', tmp,
                                    '--allow-incomplete').returncode, 0)
        with tempfile.TemporaryDirectory() as tmp:
            fake_root(tmp + '/a', [0, 1, 2, 3])
            self.assertNotEqual(report('--run-root', tmp + '/a', '--label', 't', '--out', tmp).returncode, 0)
        with tempfile.TemporaryDirectory() as tmp:
            fake_root(tmp + '/a', [0, 1, 2], sha='one')
            fake_root(tmp + '/b', [3, 4], sha='two')
            self.assertNotEqual(report('--run-root', tmp + '/a', '--run-root', tmp + '/b', '--label', 't',
                                       '--out', tmp).returncode, 0)
        with tempfile.TemporaryDirectory() as tmp:
            fake_root(tmp + '/a', [0], status='running')
            self.assertNotEqual(report('--run-root', tmp + '/a', '--label', 't', '--out', tmp).returncode, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)

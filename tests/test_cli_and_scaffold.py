"""End-to-end CPU tests for CLI commands, scaffold generation, and generalization derivation."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from kanon_bench.catalog import get_operator_entry, list_operators
from kanon_bench.cli import main as cli_main
from kanon_bench.generalization import derive_generalization_cases


class TestCliAndScaffold(unittest.TestCase):
    def _run_cli(self, *argv: str) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(list(argv))
        return rc, buf.getvalue()

    def test_verify_list_inspect_doctor(self):
        rc, out = self._run_cli('verify-manifests', '--json')
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(out)['ok'])

        rc, out = self._run_cli('doctor', '--json')
        self.assertEqual(rc, 0)
        self.assertTrue(json.loads(out)['manifests_ok'])

        rc, out = self._run_cli('list', '--chip', '910c', '--subset', 'lite', '--json')
        self.assertEqual(rc, 0)
        items = json.loads(out)
        self.assertEqual(len(items), 16)

        rc, out = self._run_cli('inspect', '--chip', '950pr', '--op', 'aten.conv1d.default', '--json')
        self.assertEqual(rc, 0)
        entry = json.loads(out)
        self.assertEqual(entry['operator'], 'aten.conv1d.default')

    def test_scaffold_ascendc_and_dsl(self):
        with tempfile.TemporaryDirectory() as tmp:
            asc_dir = Path(tmp) / 'asc_sol'
            rc, _ = self._run_cli('scaffold', '--chip', '910b', '--op', 'aten.silu.default', '--out', str(asc_dir), '--track', 'ascendc')
            self.assertEqual(rc, 0)
            self.assertTrue((asc_dir / 'candidate.py').is_file())
            self.assertTrue((asc_dir / 'kernel.cpp').is_file())
            self.assertTrue((asc_dir / 'OPERATOR_SPEC.md').is_file())
            self.assertTrue((asc_dir / 'golden_cases.json').is_file())
            self.assertIn('CUSTOM_KERNELS', (asc_dir / 'candidate.py').read_text(encoding='utf-8'))

            dsl_dir = Path(tmp) / 'dsl_sol'
            rc, _ = self._run_cli('scaffold', '--chip', '950pr', '--op', 'aten.relu.default', '--out', str(dsl_dir), '--track', 'dsl')
            self.assertEqual(rc, 0)
            self.assertTrue((dsl_dir / 'candidate.py').is_file())
            self.assertFalse((dsl_dir / 'kernel.cpp').exists())

    def test_score_cli_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / 'results'
            res_dir.mkdir()
            for o in list_operators('ascend910c', subset='lite'):
                (res_dir / f'{o.operator}.json').write_text(json.dumps({
                    'chip': 'ascend910c', 'operator': o.operator,
                    'passed': True, 'median_speedup': 1.5, 'spread_pct': 0.8,
                    'timing_method': 'ascend_mspti_balanced_median', 'attestation': 'verified',
                }), encoding='utf-8')
            rc, md = self._run_cli('score', str(res_dir), '--chip', '910c', '--subset', 'lite', '--format', 'markdown')
            self.assertEqual(rc, 0)
            self.assertIn('1.5000×', md)

            rc, js = self._run_cli('score', str(res_dir), '--chip', '910c', '--subset', 'lite', '--format', 'json')
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(json.loads(js)['geomean'], 1.5, places=6)

    def test_generalization_derives_distinct_unseen_shapes(self):
        entry = get_operator_entry('ascend910b', 'aten.silu.default')
        derived = derive_generalization_cases(entry, max_cases=3)
        self.assertGreater(len(derived), 0)
        golden_shapes = {tuple(tuple(t['shape']) for t in c['in_tensors']) for c in entry['golden_cases']}
        for c in derived:
            self.assertTrue(c['sig_id'].startswith('gen_'))
            shape_sig = tuple(tuple(t['shape']) for t in c['in_tensors'])
            self.assertNotIn(shape_sig, golden_shapes)


if __name__ == '__main__':
    unittest.main()

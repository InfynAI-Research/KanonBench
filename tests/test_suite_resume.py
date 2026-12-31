"""Public runner regressions using the shipped kernels and their measured scores."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from kanon_bench.catalog import list_operators
from kanon_bench.common.errors import ContractError
from kanon_bench.common.io import atomic_write_json
from kanon_bench.paths import kernels_dir
from kanon_bench.runner import _protocol_digest, _resolve_timer, _reusable, evaluate_suite
from kanon_bench.scoring import load_results_dir, summarize_chip_results


class TestSuiteResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = kernels_dir()
        cls.reference = json.loads((cls.root / 'VERIFIED_MANIFEST.json').read_bytes())['chips']

    def receipt(self, chip, operator, protocol):
        ref = self.reference[chip]['operators'][operator]
        method = ref['timing_method']
        shared = dict(passed=True, attestation='verified', timing_method=method,
                      candidate_sha256=ref['candidate_sha256'])
        return dict(shared, schema_version=1, benchmark='KanonBench', operator=operator,
                    chip=chip, track='ascendc', trials_requested=3, trials_passed=3,
                    requested_timing_method=method, protocol_sha256=protocol, physical_device='npu:0',
                    trials=ref['trials'], median_speedup=ref['median_speedup'],
                    trial_details=[dict(shared, score=x) for x in ref['trials']])

    def test_resume_writes_complete_summary_and_handles_missing_directory(self):
        chip = 'ascend910c'
        protocol = _protocol_digest(chip, None)
        ops = list_operators(chip, subset='smoke')
        self.assertEqual(len(ops), 5)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'results'
            output.mkdir()
            for op in ops:
                atomic_write_json(output / f'{op.operator}.json', self.receipt(chip, op.operator, protocol))
            kwargs = dict(chip=chip, output_dir=output, subset='smoke', timing_method='reference')
            summary = evaluate_suite(solutions_dir=self.root / chip, **kwargs)
            self.assertEqual(summary['passed_operators'], len(ops))
            self.assertEqual(json.loads((output / 'summary.json').read_text()), summary)
            self.assertEqual(summarize_chip_results(chip, load_results_dir(output), subset='smoke'), summary)
            self.assertTrue((output / 'summary.md').is_file())
            missing = evaluate_suite(solutions_dir=Path(tmp), **kwargs)
            self.assertEqual(missing['passed_operators'], 0)
            self.assertEqual(json.loads((output / 'summary.json').read_text()), missing)
            self.assertTrue(all(not row['passed'] and row['schema_version'] == 1
                                for row in load_results_dir(output).values()))

    def test_identical_sources_cannot_reuse_another_chips_results(self):
        op = 'aten.argmax.default'
        chip = 'ascend910c'
        protocol = _protocol_digest(chip, None)
        receipt = self.receipt(chip, op, protocol)
        self.assertEqual(self.reference['ascend910b']['operators'][op]['candidate_sha256'],
                         receipt['candidate_sha256'])
        criteria = dict(chip=chip, operator=op, track='ascendc', trials=3, devices={'npu:0'},
                        timing_method=_resolve_timer(chip, op, 'reference'), protocol=protocol,
                        candidate=self.root / chip / op)
        self.assertTrue(_reusable(receipt, **criteria))
        for change in (dict(chip='ascend910b'), dict(operator='aten.mul.Tensor'), dict(trials_passed=2),
                       dict(timing_method='ascend_profiler_balanced_median'), dict(trial_details=[]),
                       dict(protocol_sha256='0' * 64), dict(physical_device='npu:1'),
                       dict(candidate_sha256='0' * 64), dict(requested_timing_method='auto'),
                       dict(attestation='unverified'), dict(median_speedup=1e6)):
            with self.subTest(change=change):
                self.assertFalse(_reusable({**receipt, **change}, **criteria))
        with self.assertRaises(ContractError):
            summarize_chip_results('ascend910b', {op: receipt})

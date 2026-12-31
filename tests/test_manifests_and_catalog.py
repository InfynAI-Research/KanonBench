"""Tests for locked manifests, SHA-256 verification, chip aliases, and subset/stratum catalog."""
from __future__ import annotations

from collections import Counter
import shutil
import tempfile
import unittest
from pathlib import Path

from kanon_bench.catalog import (
    STRATA,
    canonical_chip,
    get_operator_entry,
    list_operators,
    load_manifest,
    verify_manifests,
)
from kanon_bench.common.errors import ContractError, EvalError
from kanon_bench.paths import manifests_dir


class TestManifestsAndCatalog(unittest.TestCase):
    def test_verify_manifests_passes_and_detects_tampering(self):
        res = verify_manifests()
        self.assertTrue(res['ok'])
        self.assertEqual(set(res['verified_files']), {'ascend_a2.json', 'ascend_a5.json', 'chips.json', 'subsets.json'})

        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / 'manifests'
            shutil.copytree(manifests_dir(), copy)
            (copy / 'ascend_a2.json').write_text((copy / 'ascend_a2.json').read_text() + ' ', encoding='utf-8')
            with self.assertRaises(EvalError):
                verify_manifests(copy)

    def test_chip_aliases_and_a2_shared_workload(self):
        self.assertEqual(canonical_chip('910b'), 'ascend910b')
        self.assertEqual(canonical_chip('Ascend910B2C'), 'ascend910b')
        self.assertEqual(canonical_chip('910c'), 'ascend910c')
        self.assertEqual(canonical_chip('Ascend910_9382'), 'ascend910c')
        self.assertEqual(canonical_chip('950pr'), 'ascend950')
        self.assertEqual(canonical_chip('Ascend950PR'), 'ascend950')
        self.assertEqual(canonical_chip('Ascend950PR_0000'), 'ascend950')
        with self.assertRaises(ContractError):
            canonical_chip('unknown_npu_999')

        m910b = load_manifest('ascend910b')
        m910c = load_manifest('ascend910c')
        m950 = load_manifest('ascend950')
        self.assertEqual(m910b, m910c)
        self.assertEqual(m910b['suite_id'], 'ascend_a2')
        self.assertEqual(m910b['profiled_on'], 'ascend910b')
        self.assertEqual(m910b['target_chips'], ['ascend910b', 'ascend910c'])
        self.assertEqual(m950['suite_id'], 'ascend_a5')
        self.assertEqual(len(m910b['kernels']), 46)
        self.assertEqual(len(m950['kernels']), 44)

    def test_excluded_non_compute_ops_removed_and_strata_unified(self):
        for chip in ('ascend910b', 'ascend910c', 'ascend950'):
            ops = list_operators(chip, subset='full')
            names = {o.operator for o in ops}
            self.assertNotIn('aten.reshape.default', names)
            self.assertNotIn('aten.to.device', names)
            for o in ops:
                self.assertIn(o.stratum, STRATA)
                self.assertIn(o.regime, ('compute_or_bw_bound', 'launch_bound_micro'))
                self.assertGreater(o.num_cases, 0)

    def test_subsets_lite_and_core_consistency(self):
        core_910b = {o.operator for o in list_operators('ascend910b', subset='core')}
        core_950 = {o.operator for o in list_operators('ascend950', subset='core')}
        self.assertEqual(len(core_910b), 42)
        self.assertEqual(core_910b, core_950)

        lite_910c = list_operators('ascend910c', subset='lite')
        lite_950 = list_operators('ascend950', subset='lite')
        self.assertEqual(len(lite_910c), 16)
        self.assertEqual({o.operator for o in lite_910c}, {o.operator for o in lite_950})
        self.assertTrue({o.operator for o in lite_910c} <= core_910b)
        counts = Counter(o.stratum for o in lite_910c)
        self.assertEqual(dict(counts), {'L1': 4, 'L2': 4, 'L3': 4, 'L4': 4})

    def test_get_operator_entry(self):
        entry = get_operator_entry('910c', 'aten.linear.default')
        self.assertEqual(entry['stratum'], 'L4')
        self.assertGreaterEqual(len(entry['golden_cases']), 1)


if __name__ == '__main__':
    unittest.main()

"""Tests for 4-dimension scoring, capping, clamping, cross-chip aggregation, and formatting."""
from __future__ import annotations

import csv
import io
import math
import unittest

from kanon_bench.catalog import list_operators
from kanon_bench.scoring import format_csv, format_markdown, summarize_chip_results, summarize_cross_chip


class TestScoringAndMetrics(unittest.TestCase):
    def test_four_dimension_scoring_math(self):
        ops = list_operators('ascend910b', subset='lite')
        # Construct deterministic scores including one <1x, one normal, and one >50x outlier
        recs = {}
        for i, o in enumerate(ops):
            if i == 0:
                sp = 100.0  # pathological outlier (>50x, capped at 10x in capped_10x_geomean)
            elif i == 1:
                sp = 0.5    # below 1x (clamped to 1.0x in clamped metrics)
            else:
                sp = 2.0
            recs[o.operator] = {
                'operator': o.operator,
                'passed': True,
                'median_speedup': sp,
                'spread_pct': 1.25,
                'timing_method': 'ascend_mspti_balanced_median',
                'attestation': 'verified',
            }

        summary = summarize_chip_results('ascend910b', recs, subset='lite')
        self.assertEqual(summary['passed_operators'], 16)
        self.assertEqual(summary['fast_p']['fast_1.0']['count'], 15)
        self.assertEqual(summary['fast_p']['fast_2.0']['count'], 15)

        expected_gm = math.exp((math.log(100.0) + math.log(0.5) + 14 * math.log(2.0)) / 16)
        expected_cap_gm = math.exp((math.log(10.0) + math.log(0.5) + 14 * math.log(2.0)) / 16)
        self.assertAlmostEqual(summary['geomean'], expected_gm, places=9)
        self.assertAlmostEqual(summary['capped_10x_geomean'], expected_cap_gm, places=9)
        self.assertGreater(summary['clamped_weighted_harmonic'], summary['weighted_harmonic'])
        self.assertIsNotNone(summary['robust_weighted_harmonic_excl_50x'])

        md = format_markdown(summary)
        self.assertIn('Breakdown by Stratum (L1–L4)', md)
        self.assertIn('Launch-Bound Micro', md)

        rows = list(csv.DictReader(io.StringIO(format_csv(summary))))
        self.assertEqual(len(rows), 16)
        self.assertEqual(rows[0]['chip'], 'ascend910b')

    def test_partial_failures_and_cross_chip_core42(self):
        core_910b = list_operators('ascend910b', subset='core')
        recs_b = {o.operator: {'passed': True, 'median_speedup': 1.5} for o in core_910b}
        recs_c = {o.operator: {'passed': True, 'median_speedup': 1.2} for o in core_910b}
        # Make one op fail on 950 and one <1.0x on 950
        recs_950 = {o.operator: {'passed': True, 'median_speedup': 1.1} for o in core_910b}
        recs_950[core_910b[0].operator] = {'passed': False, 'median_speedup': None}
        recs_950[core_910b[1].operator] = {'passed': True, 'median_speedup': 0.8}

        summaries = {
            'ascend910b': summarize_chip_results('ascend910b', recs_b, subset='core'),
            'ascend910c': summarize_chip_results('ascend910c', recs_c, subset='core'),
            'ascend950': summarize_chip_results('ascend950', recs_950, subset='core'),
        }
        cc = summarize_cross_chip(summaries)
        self.assertEqual(cc['core_total'], 42)
        self.assertEqual(cc['all_chips_passed'], 41)
        self.assertEqual(cc['all_chips_ge_1x'], 40)


if __name__ == '__main__':
    unittest.main()

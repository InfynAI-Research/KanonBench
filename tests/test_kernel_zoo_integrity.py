"""Integrity tests for the open-source 136-kernel Verified AscendC Kernel Zoo and repo hygiene."""
from __future__ import annotations

import json
from pathlib import Path
import re
import statistics
import unittest

from kanon_bench.catalog import list_operators
from kanon_bench.common.io import hash_source_tree
from kanon_bench.eval.base import static_guard_tree
from kanon_bench.paths import kernels_dir, repo_root
from kanon_bench.scoring import summarize_chip_results, summarize_cross_chip

PRIVATE_LEAK_RE = re.compile(
    r'/(?:data\d*/home|home|Users|workspace)/[a-zA-Z0-9_][^\s/]+/|'
    r'\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2}\b|'
    r'\b(?:sk-[\w-]{20,}|gh[pousr]_\w{24,}|AKIA[A-Z0-9]{16})\b|'
    r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY'
)


class TestKernelZooIntegrity(unittest.TestCase):
    def test_all_136_kernels_match_sha256_and_pass_anti_cheat_guard(self):
        kroot = kernels_dir()
        self.assertIsNotNone(kroot)
        manifest = json.loads((kroot / 'VERIFIED_MANIFEST.json').read_text(encoding='utf-8'))

        total_checked = 0
        for chip, expected_count in (('ascend910b', 46), ('ascend910c', 46), ('ascend950', 44)):
            expected_ops = {o.operator for o in list_operators(chip, subset='full')}
            chip_entry = manifest['chips'][chip]
            ops_map = chip_entry['operators']
            self.assertEqual(set(ops_map), expected_ops)
            self.assertEqual(len(ops_map), expected_count)

            for op, info in ops_map.items():
                sol_dir = kroot / info['relpath']
                self.assertTrue(sol_dir.is_dir(), f'Missing solution dir {sol_dir}')
                self.assertTrue((sol_dir / 'candidate.py').is_file(), f'Missing candidate.py in {sol_dir}')
                actual_sha = hash_source_tree(sol_dir)
                self.assertEqual(actual_sha, info['candidate_sha256'], f'SHA mismatch for {chip}/{op}')
                self.assertEqual(info['attestation'], 'verified')
                self.assertTrue(info['has_ascend_kernel'])
                self.assertEqual(info['relpath'], f'{chip}/{op}')
                groups = info['confirmation_groups']
                self.assertIn(len(groups), (1, 2))
                for group in groups + info.get('supplemental_groups', []):
                    self.assertEqual(len(group['trials']), 3)
                    self.assertEqual(len(set(group['raw_report_sha256s'])), 3)
                    self.assertEqual(statistics.median(group['trials']), group['median_speedup'])
                self.assertIn(info['selected_group'], range(len(groups)))
                self.assertEqual(groups[info['selected_group']]['trials'], info['trials'])
                self.assertEqual(statistics.median(info['trials']), info['median_speedup'])
                self.assertEqual(info['median_speedup'], min(g['median_speedup'] for g in groups))
                reasons = static_guard_tree(
                    sol_dir, allow_cmake=True, forbid_native_target=op, forbid_compute_delegation=True,
                )
                self.assertEqual(reasons, [], f'Static guard rejected published kernel {chip}/{op}: {reasons}')
                total_checked += 1

        self.assertEqual(total_checked, 136)

    def assert_metrics_equal(self, actual, expected):
        # Platform libm implementations may differ in the last bits of log/exp.
        if isinstance(expected, float):
            self.assertAlmostEqual(actual, expected, places=9)
        elif isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected))
            for key, value in expected.items():
                self.assert_metrics_equal(actual[key], value)
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected))
            for left, right in zip(actual, expected):
                self.assert_metrics_equal(left, right)
        else:
            self.assertEqual(actual, expected)

    def test_leaderboard_matches_verified_manifest(self):
        root = repo_root()
        self.assertIsNotNone(root)
        vm = json.loads((root / 'kernels' / 'VERIFIED_MANIFEST.json').read_text(encoding='utf-8'))
        lb = json.loads((root / 'leaderboard' / 'verified_ascendc_v1.json').read_text(encoding='utf-8'))
        for subset, section in [('full', 'full'), ('core', 'core42'), ('lite', 'lite16')]:
            summaries = {}
            for chip, entry in vm['chips'].items():
                summary = summarize_chip_results(chip, entry['operators'], subset=subset)
                # The published leaderboard has one schema version on the outer document.
                self.assert_metrics_equal(summary, dict(lb[section][chip], schema_version=1))
                summaries[chip] = summary
            if subset == 'core':
                self.assert_metrics_equal(summarize_cross_chip(summaries),
                                          dict(lb['cross_chip_core42'], schema_version=1))

    def test_zero_private_paths_or_secrets_in_repository(self):
        root = repo_root()
        self.assertIsNotNone(root)
        hits = []
        for sub in ('src', 'tests', '.github', 'manifests', 'kernels', 'leaderboard', 'docs',
                    'README.md', 'README_zh.md', 'pyproject.toml', 'LICENSE', 'CHANGELOG.md'):
            p = root / sub
            files = [p] if p.is_file() else [f for f in p.rglob('*') if f.is_file() and '__pycache__' not in f.parts
                                                   and not any(n.endswith('.egg-info') for n in f.parts)]
            for f in files:
                text = f.read_text(encoding='utf-8', errors='replace')
                m = PRIVATE_LEAK_RE.search(text)
                if m:
                    hits.append(str(f.relative_to(root)))
        self.assertEqual(hits, [], f'Found internal path/host/secret leaks: {hits}')


if __name__ == '__main__':
    unittest.main()

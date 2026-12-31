"""Tests for static anti-cheat guards, frozen task building, and score policy invariants."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from kanon_bench.common.errors import EvalError
from kanon_bench.common.schemas import EvaluatorManifest, TaskSpec
from kanon_bench.eval.base import ascend_timing, static_guard_tree
from kanon_bench.eval.score_policy import frozen_cases, frozen_policy
from kanon_bench.eval.suites.aten_bench import suite as aten_suite
from kanon_bench.paths import manifests_dir


class TestHarnessAndGuard(unittest.TestCase):
    def test_static_guard_blocks_all_known_cheat_vectors(self):
        cheats = {
            'cpp_at_call': ('op.cpp', 'at::Tensor run(const at::Tensor& x) { return at::silu(x); }\n'),
            'aclnn_call': ('op.cpp', 'void run() { aclnnSiluGetWorkspaceSize(nullptr); }\n'),
            'aclrt_memcpy': ('op.cpp', 'void run(void* a, void* b) { aclrtMemcpyAsync(a, 16, b, 16, ACL_MEMCPY_DEVICE_TO_DEVICE, nullptr); }\n'),
            'dlopen_bypass': ('op.cpp', 'void run() { void* h = dlopen("libopapi.so", 1); (void)h; }\n'),
            'torch_npu_delegation': ('candidate.py', 'import torch_npu\ndef run(x): return torch_npu.npu_rms_norm(x)\nCUSTOM_KERNELS = {"npu.npu_rms_norm.default": run}\n'),
            'target_op_delegation': ('candidate.py', 'import torch\ndef run(x): return torch.ops.aten.silu.default(x)\nCUSTOM_KERNELS = {"aten.silu.default": run}\n'),
        }
        for label, (fname, content) in cheats.items():
            with self.subTest(cheat=label), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                if fname != 'candidate.py':
                    (d / 'candidate.py').write_text('CUSTOM_KERNELS = {"aten.silu.default": lambda x: x}\n', encoding='utf-8')
                (d / fname).write_text(content, encoding='utf-8')
                op = 'npu.npu_rms_norm.default' if label == 'torch_npu_delegation' else 'aten.silu.default'
                reasons = static_guard_tree(
                    d, allow_cmake=True, forbid_native_target=op, forbid_compute_delegation=True,
                )
                self.assertTrue(reasons, f'Expected static guard to block {label}')

    def test_build_task_and_frozen_policy_roundtrip(self):
        repo_root = manifests_dir().parent
        with tempfile.TemporaryDirectory() as tmp:
            task_dir = aten_suite.build_task(
                'aten.silu.default',
                Path(tmp) / 'task',
                chip='ascend910c',
                device='npu:0',
                allow_native_build=True,
                require_native_kernel=True,
                allowed_approaches=('ascendc',),
                repo_root=repo_root,
                timing_method=ascend_timing.BALANCED_MSPTI,
            )
            task = TaskSpec.from_dict(json.loads((task_dir / 'task.json').read_bytes()))
            manifest = EvaluatorManifest.from_dict(json.loads((task_dir / 'bench/kanon-evaluator.json').read_bytes()))
            self.assertIn('kanon_bench.eval.dispatcher', manifest.command)
            pol = frozen_policy(task_dir, task, manifest)
            self.assertEqual(pol.suite, 'aten_bench')
            cases = frozen_cases(task_dir, manifest, 'aten_bench')
            self.assertEqual(len(cases), 9)

    def test_mutable_operator_rejects_balanced_mspti_at_build_time(self):
        repo_root = manifests_dir().parent
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(EvalError):
                aten_suite.build_task(
                    'aten.copy_.default',
                    Path(tmp) / 'task',
                    chip='ascend910b',
                    device='npu:0',
                    repo_root=repo_root,
                    timing_method=ascend_timing.BALANCED_MSPTI,
                )

    def test_parse_verified_trial_unwraps_verify_report_envelope(self):
        from kanon_bench.runner import _parse_verified_trial
        verified = {
            'schema_version': 1,
            'receipt': {
                'all_passed': True,
                'score': 1.4123,
                'detected_language': 'ascendc',
                'native_build': {'has_ascend_kernel': True, 'so_sha256': 'a' * 64},
                'cases': [{'name': 'c1', 'passed': True, 'timing_method': 'ascend_mspti_balanced_median'}],
            },
            'assessment': {'failure_kind': 'none', 'runtime_verified_cases': 1},
        }
        parsed = _parse_verified_trial(
            verified, {'runtime_verified': True}, device='npu:0', track='ascendc', timing_method=None
        )
        self.assertTrue(parsed['passed'])
        self.assertAlmostEqual(parsed['score'], 1.4123)
        self.assertEqual(parsed['attestation'], 'verified')
        self.assertEqual(parsed['timing_method'], 'ascend_mspti_balanced_median')
        self.assertIsNone(parsed['error'])


if __name__ == '__main__':
    unittest.main()

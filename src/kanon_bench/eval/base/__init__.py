"""Shared evaluation primitives; numerical runtimes are not loaded at discovery."""
from kanon_bench.common.schemas import EvaluatorManifest, EvaluatorReportMapping
from .attestation import attest_runtime_dsos, detect_runtime_language, static_guard_tree
from .builder import ASCENDC_CMAKELISTS_TEMPLATE, build_native_extension, elf_device_evidence, native_source_key
from .protocol import normalize_eval_report, write_evaluator_manifest
from .sandbox import (detect_bwrap, ensure_ascend_device_filter, narrow_visible_devices, parse_device,
                      run_isolated_subprocess, select_unprivileged_account)
from .scoring import geometric_mean_speedup, hap_case_score, hap_rollup, weighted_harmonic_speedup


def __getattr__(name):
    # Keep the executable module out of sys.modules until requested (python -m).
    if name in ('load_torch_runtime', 'run_isolated_cases', 'worker_main'):
        from . import wire
        return getattr(wire, name)
    raise AttributeError(name)


__all__ = ('ASCENDC_CMAKELISTS_TEMPLATE', 'EvaluatorManifest', 'EvaluatorReportMapping', 'attest_runtime_dsos',
           'build_native_extension', 'detect_bwrap', 'detect_runtime_language', 'elf_device_evidence',
           'ensure_ascend_device_filter', 'geometric_mean_speedup', 'hap_case_score', 'hap_rollup',
           'load_torch_runtime', 'narrow_visible_devices', 'native_source_key', 'normalize_eval_report', 'parse_device',
           'run_isolated_cases', 'run_isolated_subprocess', 'select_unprivileged_account', 'static_guard_tree',
           'weighted_harmonic_speedup', 'worker_main', 'write_evaluator_manifest')

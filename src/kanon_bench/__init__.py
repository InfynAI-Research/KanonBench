"""KanonBench: Trace-grounded, multi-shape, multi-generation Ascend NPU kernel benchmark."""
from kanon_bench.catalog import (
    SUPPORTED_CHIPS,
    SUPPORTED_SUBSETS,
    canonical_chip,
    get_operator_entry,
    list_operators,
    load_manifest,
    verify_manifests,
)
from kanon_bench.runner import check_candidate, doctor, evaluate_candidate, evaluate_suite
from kanon_bench.scaffold import scaffold_operator
from kanon_bench.scoring import format_csv, format_markdown, summarize_chip_results, summarize_cross_chip

__version__ = '0.1.0'

__all__ = (
    '__version__',
    'SUPPORTED_CHIPS',
    'SUPPORTED_SUBSETS',
    'canonical_chip',
    'list_operators',
    'get_operator_entry',
    'load_manifest',
    'verify_manifests',
    'scaffold_operator',
    'doctor',
    'check_candidate',
    'evaluate_candidate',
    'evaluate_suite',
    'summarize_chip_results',
    'summarize_cross_chip',
    'format_markdown',
    'format_csv',
)

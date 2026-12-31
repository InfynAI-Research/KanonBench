"""Generate starter candidate workspaces and operator specifications."""
from __future__ import annotations

import json
from pathlib import Path

from kanon_bench.catalog import canonical_chip, get_operator_entry
from kanon_bench.eval.suites.aten_bench.suite import EXACT_VALUE_OPS, INPLACE_OPS


def scaffold_operator(
    chip: str,
    operator: str,
    out_dir: Path,
    *,
    track: str = 'ascendc',
    overwrite: bool = False,
    base_dir: Path | None = None,
) -> Path:
    """Create a starter submission directory with candidate.py and OPERATOR_SPEC.md."""
    key = canonical_chip(chip)
    entry = get_operator_entry(key, operator, base_dir)
    dest = Path(out_dir).resolve()
    if dest.exists() and any(dest.iterdir()) and not overwrite:
        raise FileExistsError(f'Destination {dest} is non-empty; pass overwrite=True to replace.')
    dest.mkdir(parents=True, exist_ok=True)

    op_base = operator.split('.')[1]
    in_place = op_base in INPLACE_OPS or op_base.endswith('_')
    exact = op_base in EXACT_VALUE_OPS

    if track == 'ascendc':
        cand_src = (
            '"""Starter candidate for KanonBench (Pure AscendC track).\n\n'
            'Replace the placeholder extension call with your AscendC kernel implementation.\n'
            'Calling torch.ops.* / at::* / aclnn* for the target operator is prohibited on NPU.\n'
            '"""\n'
            'import importlib.util\n'
            'from pathlib import Path\n'
            'import torch\n'
            + ('import torch_npu  # noqa: F401\n' if operator.startswith('npu.') else '')
            + '\n'
            '_EXT = None\n\n\n'
            'def _load_ext():\n'
            '    global _EXT\n'
            '    if _EXT is not None:\n'
            '        return _EXT\n'
            '    so_files = sorted(Path(__file__).resolve().parent.glob("*.so"))\n'
            '    if not so_files:\n'
            '        raise RuntimeError("Native AscendC extension (.so) not built or loaded.")\n'
            '    spec = importlib.util.spec_from_file_location("kanon_op", so_files[0])\n'
            '    mod = importlib.util.module_from_spec(spec)\n'
            '    spec.loader.exec_module(mod)\n'
            '    _EXT = mod\n'
            '    return mod\n\n\n'
            'def run(*args, **kwargs):\n'
            '    return _load_ext().run(*args, **kwargs)\n\n\n'
            f'CUSTOM_KERNELS = {{{operator!r}: run}}\n'
        )
        (dest / 'candidate.py').write_text(cand_src, encoding='utf-8')
        kernel_cpp = (
            '// Placeholder AscendC kernel template — implement your device kernel here.\n'
            '#include "kernel_operator.h"\n\n'
            'extern "C" __global__ __aicore__ void kanon_placeholder_kernel(GM_ADDR x, GM_ADDR y) {\n'
            '    // TODO: implement AscendC tiling, DataCopy, compute, and DataCopy out.\n'
            '    (void)x;\n'
            '    (void)y;\n'
            '}\n'
        )
        (dest / 'kernel.cpp').write_text(kernel_cpp, encoding='utf-8')
    else:
        cand_src = (
            f'"""Starter candidate for KanonBench ({track} track)."""\n'
            'import torch\n'
            + ('import torch_npu  # noqa: F401\n' if operator.startswith('npu.') else '')
            + '\n\n'
            'def run(*args, **kwargs):\n'
            '    # TODO: replace with your Triton-Ascend / DSL kernel implementation.\n'
            '    raise NotImplementedError("Implement your custom kernel here.")\n\n\n'
            f'CUSTOM_KERNELS = {{{operator!r}: run}}\n'
        )
        (dest / 'candidate.py').write_text(cand_src, encoding='utf-8')

    # Write rich OPERATOR_SPEC.md for human engineers and LLM agents
    lines = [
        f'# {operator} ({key})',
        '',
        f'- **Schema**: `{entry.get("schema", "")}`',
        f'- **Stratum**: `{entry.get("stratum")}` ({entry.get("stratum_label", "")})',
        f'- **Category**: `{entry.get("category", "")}`',
        f'- **Global Production Time Share**: `{entry.get("global_time_pct")}%`',
        f'- **Regime**: `{entry.get("regime")}` (median case: `{entry.get("median_case_us")} µs`)',
        f'- **In-Place**: `{in_place}`',
        f'- **Exact Value Check**: `{exact}`',
        f'- **Entrypoint**: `candidate:CUSTOM_KERNELS[{operator!r}]`',
        '',
        '## Golden Cases',
        '',
        '| # | `sig_id` | Phase | Role | Weight % | Mean µs | Non-Contig | Inputs | Outputs |',
        '|---:|---|---|---|---:|---:|---|---|---|',
    ]
    for i, c in enumerate(entry['golden_cases'], 1):
        w = c.get('cluster_time_pct', c.get('time_pct', 0.0))
        lines.append(
            f"| {i} | `{c['sig_id']}` | {c.get('phase', '')} | {c.get('golden_role', '')} | "
            f"{w:.3f} | {c.get('mean_us', 0.0):.2f} | {bool(c.get('non_contiguous', False))} | "
            f"`{c.get('in_str', '')}` | `{c.get('out_str', '')}` |"
        )
    lines.extend([
        '',
        '## Evaluation Commands',
        '',
        '```bash',
        f'kanon-bench check --chip {key} --op {operator} --candidate {dest} --device npu:0',
        f'kanon-bench eval  --chip {key} --op {operator} --candidate {dest} --device npu:0 --track {track} --trials 3',
        '```',
    ])
    (dest / 'OPERATOR_SPEC.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (dest / 'golden_cases.json').write_text(
        json.dumps(entry['golden_cases'], indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    return dest

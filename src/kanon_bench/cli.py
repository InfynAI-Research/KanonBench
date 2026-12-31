"""Command-line interface for KanonBench (`kanon-bench` / `kbench`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from kanon_bench.catalog import (
    STRATA,
    SUPPORTED_CHIPS,
    SUPPORTED_SUBSETS,
    canonical_chip,
    get_operator_entry,
    list_operators,
    verify_manifests,
)
from kanon_bench.runner import TRACK_POLICIES, check_candidate, doctor, evaluate_candidate, evaluate_suite
from kanon_bench.scaffold import scaffold_operator
from kanon_bench.scoring import (
    format_csv,
    format_markdown,
    load_results_dir,
    summarize_chip_results,
    summarize_cross_chip,
)


def _cmd_doctor(args: argparse.Namespace) -> int:
    info = doctor()
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0 if info.get('manifests_ok') else 1
    print(f"KanonBench Environment Doctor")
    print(f"  Python            : {info['python']} ({info['arch']})")
    print(f"  PyTorch / NPU     : torch={info['torch']}  torch_npu={info['torch_npu']}  triton={info['triton']}")
    print(f"  CANN Version      : {info['cann_version'] or 'not detected'}")
    print(f"  Tools             : bisheng={'ok' if info['tools']['bisheng'] else 'missing'}  "
          f"msprof={'ok' if info['tools']['msprof'] else 'missing'}  "
          f"cmake={'ok' if info['tools']['cmake'] else 'missing'}  "
          f"gcc={'ok' if info['tools']['gcc'] else 'missing'}")
    print(f"  MSPTI Native      : {'available' if info['libmspti_loaded'] else 'unavailable (will use BALANCED_PROFILER)'}")
    print(f"  Visible NPUs      : {', '.join(info['npu_devices']) if info['npu_devices'] else 'none'}")
    print(f"  Isolation (NPU)   : {info['isolation_mode_npu']}")
    print(f"  Manifests         : {'OK' if info['manifests_ok'] else 'FAILED'} ({info.get('manifests_dir', info.get('manifests_error'))})")
    print(f"  Recommended Timer : {info['recommended_timing_method']}")
    return 0 if info.get('manifests_ok') else 1


def _cmd_verify_manifests(args: argparse.Namespace) -> int:
    res = verify_manifests()
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Verified {len(res['verified_files'])} manifest files in {res['manifests_dir']}:")
        for name, digest in res['verified_files'].items():
            print(f"  OK  {digest[:16]}  {name}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    ops = list_operators(args.chip, subset=args.subset, stratum=args.stratum, regime=args.regime)
    if args.json:
        print(json.dumps([op.__dict__ for op in ops], indent=2, ensure_ascii=False))
        return 0
    print(f"Chip: {canonical_chip(args.chip)} | Subset: {args.subset} | Operators: {len(ops)}")
    print(f"{'Rank':>4}  {'Stratum':7}  {'Regime':6}  {'Weight%':>7}  {'Cases':>5}  {'Med(us)':>8}  Operator")
    print('-' * 88)
    for o in ops:
        reg = 'micro' if o.regime == 'launch_bound_micro' else 'std'
        med = f'{o.median_case_us:.2f}' if o.median_case_us is not None else '-'
        print(f"{o.rank:4d}  {o.stratum:7s}  {reg:6s}  {o.global_time_pct:7.3f}  {o.num_cases:5d}  {med:>8s}  {o.operator}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    entry = get_operator_entry(args.chip, args.op)
    if args.json:
        print(json.dumps(entry, indent=2, ensure_ascii=False))
        return 0
    print(f"Operator : {entry['operator']} ({canonical_chip(args.chip)})")
    print(f"Schema   : {entry.get('schema', '')}")
    print(f"Stratum  : {entry['stratum']} ({entry.get('stratum_label', '')}) | Category: {entry.get('category')}")
    print(f"Weight   : {entry['global_time_pct']:.3f}% | Regime: {entry['regime']} (median {entry.get('median_case_us')} us)")
    print(f"Cases    : {len(entry['golden_cases'])}")
    for i, c in enumerate(entry['golden_cases'], 1):
        w = c.get('cluster_time_pct', c.get('time_pct', 0.0))
        print(f"  [{i:2d}] {c['sig_id']}  {c.get('phase',''):7s}  w={w:6.3f}%  mean={c.get('mean_us',0):8.2f}us  "
              f"non_contig={bool(c.get('non_contiguous', False))}  in=({c.get('in_str','')}) -> ({c.get('out_str','')})")
    return 0


def _cmd_scaffold(args: argparse.Namespace) -> int:
    dest = scaffold_operator(args.chip, args.op, Path(args.out), track=args.track, overwrite=args.overwrite)
    print(f"Scaffolded {args.op} ({canonical_chip(args.chip)}, track={args.track}) at {dest}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    res = check_candidate(
        chip=args.chip,
        operator=args.op,
        candidate_dir=Path(args.candidate),
        device=args.device,
        track=args.track,
        case_name=args.case,
        timeout=args.timeout,
        generalization=args.generalization,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res['passed'] else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    res = evaluate_candidate(
        chip=args.chip,
        operator=args.op,
        candidate_dir=Path(args.candidate),
        device=args.device,
        track=args.track,
        trials=args.trials,
        timing_method=args.timing_method,
        timeout=args.timeout,
        out_path=Path(args.out) if args.out else None,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        status = 'PASS' if res['passed'] else 'FAIL'
        sp = f"{res['median_speedup']:.4f}x" if res['median_speedup'] else '-'
        spread = f"{res['spread_pct']:.2f}%" if res['spread_pct'] is not None else '-'
        print(f"[{status}] {res['chip']} {res['operator']} | median={sp} (trials={res['trials']}, spread={spread}) "
              f"| timer={res['timing_method']} | attestation={res['attestation']}")
        if res.get('error'):
            print(f"  Error: {res['error']}")
    return 0 if res['passed'] else 1


def _cmd_eval_suite(args: argparse.Namespace) -> int:
    devices = [d.strip() for d in args.devices.split(',') if d.strip()]
    summary = evaluate_suite(
        chip=args.chip,
        solutions_dir=Path(args.solutions_dir),
        output_dir=Path(args.output_dir),
        subset=args.subset,
        devices=devices,
        track=args.track,
        trials=args.trials,
        timing_method=args.timing_method,
        timeout=args.timeout,
        resume=not args.no_resume,
    )
    print(format_markdown(summary, include_operators=False))
    print(f"Full reports written to {Path(args.output_dir).resolve()}")
    return 0 if summary['passed_operators'] == summary['total_operators'] else 1


def _cmd_score(args: argparse.Namespace) -> int:
    results_dir = Path(args.results_dir)
    if args.cross_chip:
        chip_summaries = {}
        for chip in SUPPORTED_CHIPS:
            sub = results_dir / chip
            if sub.is_dir():
                recs = load_results_dir(sub)
                if recs:
                    chip_summaries[chip] = summarize_chip_results(chip, recs, subset=args.subset)
        cc = summarize_cross_chip(chip_summaries)
        print(json.dumps({'schema_version': 1, 'cross_chip': cc, 'chips': chip_summaries}, indent=2, ensure_ascii=False))
        return 0
    if not args.chip:
        raise SystemExit('--chip is required unless --cross-chip is specified.')
    recs = load_results_dir(results_dir)
    summary = summarize_chip_results(args.chip, recs, subset=args.subset)
    if args.format == 'json':
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    elif args.format == 'csv':
        print(format_csv(summary), end='')
    else:
        print(format_markdown(summary, include_operators=not args.compact))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='kanon-bench', description='KanonBench: Ascend NPU Production Hotspot Kernel Benchmark')
    sub = p.add_subparsers(dest='command', required=True)

    sp = sub.add_parser('doctor', help='Diagnose Python, PyTorch, CANN, NPU, isolation, and manifest health')
    sp.add_argument('--json', action='store_true')
    sp.set_defaults(func=_cmd_doctor)

    sp = sub.add_parser('verify-manifests', help='Verify SHA-256 integrity of locked benchmark manifests')
    sp.add_argument('--json', action='store_true')
    sp.set_defaults(func=_cmd_verify_manifests)

    sp = sub.add_parser('list', help='List operators for a target Ascend chip')
    sp.add_argument('--chip', required=True, help='ascend910b | ascend910c | ascend950 (aliases: 910b, 910c, 950pr)')
    sp.add_argument('--subset', default='full', choices=SUPPORTED_SUBSETS)
    sp.add_argument('--stratum', choices=STRATA)
    sp.add_argument('--regime', choices=('compute_or_bw_bound', 'launch_bound_micro'))
    sp.add_argument('--json', action='store_true')
    sp.set_defaults(func=_cmd_list)

    sp = sub.add_parser('inspect', help='Inspect golden cases, shapes, dtypes, and weights of one operator')
    sp.add_argument('--chip', required=True)
    sp.add_argument('--op', required=True)
    sp.add_argument('--json', action='store_true')
    sp.set_defaults(func=_cmd_inspect)

    sp = sub.add_parser('scaffold', help='Generate a starter submission directory and OPERATOR_SPEC.md')
    sp.add_argument('--chip', required=True)
    sp.add_argument('--op', required=True)
    sp.add_argument('--out', required=True)
    sp.add_argument('--track', default='ascendc', choices=tuple(TRACK_POLICIES))
    sp.add_argument('--overwrite', action='store_true')
    sp.set_defaults(func=_cmd_scaffold)

    sp = sub.add_parser('check', help='Fast correctness and static anti-cheat check')
    sp.add_argument('--chip', required=True)
    sp.add_argument('--op', required=True)
    sp.add_argument('--candidate', required=True)
    sp.add_argument('--device', default='npu:0')
    sp.add_argument('--track', default='ascendc', choices=tuple(TRACK_POLICIES))
    sp.add_argument('--case', help='Optional single sig_id to check')
    sp.add_argument('--generalization', action='store_true', help='Also verify derived unseen edge shapes')
    sp.add_argument('--timeout', type=float, default=300.0)
    sp.set_defaults(func=_cmd_check)

    sp = sub.add_parser('eval', help='Evaluate one candidate with hardware-attested balanced timing (default 3x)')
    sp.add_argument('--chip', required=True)
    sp.add_argument('--op', required=True)
    sp.add_argument('--candidate', required=True)
    sp.add_argument('--device', default='npu:0')
    sp.add_argument('--track', default='ascendc', choices=tuple(TRACK_POLICIES))
    sp.add_argument('--trials', type=int, default=3)
    sp.add_argument('--timing-method', default='auto',
                    choices=('auto', 'reference', 'ascend_mspti_balanced_median', 'ascend_profiler_balanced_median'))
    sp.add_argument('--timeout', type=float, help='Per trial in seconds (default 1200 MSPTI, 7200 Profiler)')
    sp.add_argument('--out', help='Optional path to write JSON receipt')
    sp.add_argument('--json', action='store_true')
    sp.set_defaults(func=_cmd_eval)

    sp = sub.add_parser('eval-suite', help='Batch-evaluate a directory of per-operator submissions across NPU devices')
    sp.add_argument('--chip', required=True)
    sp.add_argument('--solutions-dir', required=True)
    sp.add_argument('--output-dir', required=True)
    sp.add_argument('--subset', default='full', choices=SUPPORTED_SUBSETS)
    sp.add_argument('--devices', default='npu:0', help='Comma-separated devices, e.g. npu:0,npu:1,npu:2,npu:3')
    sp.add_argument('--track', default='ascendc', choices=tuple(TRACK_POLICIES))
    sp.add_argument('--trials', type=int, default=3)
    sp.add_argument('--timing-method', default='auto',
                    choices=('auto', 'reference', 'ascend_mspti_balanced_median', 'ascend_profiler_balanced_median'))
    sp.add_argument('--timeout', type=float, help='Per trial in seconds (default 1200 MSPTI, 7200 Profiler)')
    sp.add_argument('--no-resume', action='store_true')
    sp.set_defaults(func=_cmd_eval_suite)

    sp = sub.add_parser('score', help='Aggregate evaluation receipts into the 4-dimension KanonBench leaderboard')
    sp.add_argument('results_dir')
    sp.add_argument('--chip')
    sp.add_argument('--subset', default='full', choices=SUPPORTED_SUBSETS)
    sp.add_argument('--format', default='markdown', choices=('markdown', 'json', 'csv'))
    sp.add_argument('--compact', action='store_true', help='Omit per-operator table in markdown output')
    sp.add_argument('--cross-chip', action='store_true', help='Aggregate chip subdirectories into Core-42 cross-chip summary')
    sp.set_defaults(func=_cmd_score)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())

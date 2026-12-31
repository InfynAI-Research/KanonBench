"""The public, frozen part of a paired evaluator and its optimizer-facing reports."""
from collections.abc import Sequence
import json
import os

from kanon_bench.common.errors import EvalError
from kanon_bench.common.io import relative_path, require_finite_number
from kanon_bench.common.optimization import (CandidateABI, Capabilities, DeviceRequirements, Objective, OptimizationContract,
                                 PolicyRules, PublicCases, VerifierPolicy, require_optimization_contract)
from kanon_bench.common.schemas import TaskSpec, is_public_case, sanitize_diagnostics
from kanon_bench.common.scoring import effective_case_weights
from kanon_bench.eval.base import scoring
from kanon_bench.eval.base.sandbox import parse_device


def optimization(cases, spec, device, *, starter, metric, in_place, forbidden_calls=(), engine=None, input_keys=None):
    projected = tuple(dict(name=c.name, axes=c.axes, tolerance=c.tolerance,
                           inputs=c.inputs if input_keys is None else {k: c.inputs[k] for k in input_keys if k in c.inputs},
                           weight=c.inputs.get('weight'),
                           **{k: c.inputs[k] for k in ('layout', 'kwargs') if k in c.inputs})
                      for c in cases if is_public_case(c.name, c.inputs) and is_public_case(c.name, c.axes))
    policy = spec.get('weight_policy')
    if policy is None:
        policy = 'explicit' if any(c['weight'] is not None for c in projected) else 'baseline_time'
    # Public generation for some stateful operators requires geometry from a private packet.
    replay = bool(projected) and not spec.get('case_generation')
    paired = replay and (engine is None or engine.get('private_production_sha256') is None)
    sweep = paired and (engine is None or policy == 'baseline_time' or any(c['weight'] for c in projected))
    kind, _ = parse_device(device)
    ordinals = tuple(spec['devices']) if engine is not None and kind != 'cpu' else ()
    mode = 'multi_device' if len(ordinals) > 1 else 'pinned' if ordinals else 'interchangeable'
    mutations = tuple(spec.get('mutates_inputs', ()))
    if engine is None:
        mutations = tuple(dict.fromkeys('.'.join(map(str, path)) for c in projected
                                        for path in c['inputs'].get('mutated_paths', ())))
    rules = PolicyRules(allow_native_build=spec['allow_native_build'], require_native_kernel=spec['require_native_kernel'],
                        allowed_languages=tuple(spec['allowed_approaches']), forbidden_calls=forbidden_calls,
                        in_place=in_place, mutated_paths=mutations)
    return OptimizationContract(
        candidate_abi=CandidateABI(spec.get('native_target_name'), (spec['entrypoint'],), (starter,), rules),
        public_cases=PublicCases(weight_policy=policy, cases=projected),
        objective=Objective(metric=metric, direction='higher', is_speedup_ratio=True, decomposition='weighted_harmonic'),
        capabilities=Capabilities(public_baseline=paired, check_public=paired, controlled_sweep=sweep,
                                  hardware_replay=replay),
        device_requirements=DeviceRequirements(mode=mode, kind=kind, ordinals=ordinals),
        verifier_policy=VerifierPolicy(kind='engine_gate' if engine is not None else 'paired',
                                       timing_method=spec.get('timing_method'),
                                       timing_mode=spec.get('timing_mode', 'eager'),
                                       graph_replay_steps=spec.get('graph_replay_steps'),
                                       state_replay_mode=spec.get('state_replay_mode'),
                                       require_runtime_attestation=spec['require_native_kernel'],
                                       min_score=engine.get('min_speedup', 1.) if engine is not None else None)
    ).to_dict()


def select_public(root, manifest, descriptors, mode, names, timeout):
    """Select by the frozen public contract. Keep original indices for deterministic input generation."""
    if ('KANON_JUDGE_HIDDEN_DIR' in os.environ or 'task.json' not in manifest.fixed_inputs
            or require_finite_number(timeout, 'timeout') <= 0):
        raise EvalError('public evaluation requires frozen public inputs and a positive timeout')
    task = TaskSpec.from_dict(json.loads((root / 'task.json').read_bytes()))
    contract = require_optimization_contract(task, manifest)
    capabilities = contract.capabilities
    enabled = {'public_baseline': capabilities.public_baseline, 'public_check': capabilities.check_public,
               'public_qualify': capabilities.check_public, 'public_sweep': capabilities.controlled_sweep}
    if not enabled.get(mode):
        raise EvalError('public operation unavailable')
    public = {case['name']: case for case in contract.public_cases.cases}
    visible = {c.name for c in task.cases if is_public_case(c.name, c.inputs) and is_public_case(c.name, c.axes)}
    if tuple(name for name, _ in descriptors) != manifest.required_cases[:len(descriptors)]:
        raise EvalError('public descriptors differ from manifest')
    indexed = {name: (i, name, desc) for i, (name, desc) in enumerate(descriptors)
               if name in visible and name in public and is_public_case(name, desc)
               and not {'private_digest', 'private_trajectory', 'private_context'} & desc.keys()}
    if mode in ('public_qualify', 'public_baseline'):
        names = tuple(public)
    if (indexed.keys() != public.keys() or isinstance(names, str) or not isinstance(names, Sequence) or not names
            or any(not isinstance(n, str) or n not in indexed for n in names) or len(set(names)) != len(names)):
        raise EvalError('unknown public case')
    if mode == 'public_sweep' and all(public[name]['weight'] == 0 for name in names):
        raise EvalError('public sweep needs a positive case weight')
    for name in names:
        desc = indexed[name][2]
        for key in ('path', 'alternate_path'):
            if key in desc:
                rel = relative_path(desc[key], 'sample')
                if (f'samples/{rel.as_posix()}' not in manifest.fixed_inputs
                        or not all(is_public_case(part) for part in rel.parts)):
                    raise EvalError('invalid public sample')
    return [indexed[name] for name in names]


def public_report(mode, report, spec):
    """Project only the requested result. A correctness probe must not convey timings."""
    rows = report['cases']
    result = dict(schema_version=1, kind=mode)
    method = spec.get('timing_method') or next((r['timing_method'] for r in rows if r.get('timing_method')), None)
    if mode == 'public_baseline':
        return dict(result, timing_method=method,
                    cases=[dict(case_name=r['case_name'], passed=r['passed'], baseline_us=r.get('baseline_us'))
                           for r in rows])
    if 'candidate_sha256' not in report:
        raise EvalError('could not stage candidate source tree')
    result['candidate_sha256'] = report['candidate_sha256']
    allowed = ('stage', 'match_ratio', 'max_abs_diff', 'max_rel_diff', 'runtime_verified',
               'compiler_diagnostic', 'error_class', 'error_message_redacted')
    cases = []
    for row in rows:
        diagnostics = sanitize_diagnostics({**report['diagnostics'], **row.get('profiler', {})})
        cases.append(dict(case_name=row['case_name'], passed=row['passed'],
                          diagnostics={k: diagnostics[k] for k in allowed if k in diagnostics}))
    if mode == 'public_check':
        case, = cases
        return dict(result, **case)
    passed = sum(c['passed'] for c in cases)
    result.update(cases=cases, all_passed=bool(cases) and passed == len(cases))
    if mode == 'public_qualify':
        return dict(result, passed_cases=passed, total_cases=len(cases))
    weights = effective_case_weights(rows, weight_policy='explicit' if 'weight' in rows[0] else 'baseline_time',
                                     baseline_us_by_name={r['case_name']: r.get('baseline_us') for r in rows})
    for case, row in zip(cases, rows, strict=True):
        case.update({k: row[k] for k in ('baseline_us', 'candidate_us', 'speedup') if k in row})
        if weights is not None:
            case['weight'] = weights[case['case_name']]
    score = scoring.weighted_harmonic_speedup(cases) if weights is not None else None
    return dict(result, timing_method=method, score=score, all_passed=score is not None)

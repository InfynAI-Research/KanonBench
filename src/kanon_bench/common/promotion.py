"""A promoted score is the median of three receipts from one frozen candidate."""
from dataclasses import replace
from math import isclose, isfinite
from statistics import median

from .errors import ContractError
from .io import require_finite_number, require_sha256, sha256_json
from .schemas import ConfirmationSummary, EvalReceipt, RoundRecord


def is_ratio_metric(metric_name: str, is_speedup_ratio: bool | None = None) -> bool:
    if is_speedup_ratio is not None:
        return is_speedup_ratio
    return metric_name.lower().endswith(('speedup', 'ratio'))


def positive_score(value):
    if type(value) not in (int, float) or value <= 0:
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def better_score(score, previous, direction):
    """Keep the incumbent when measurements tie."""
    return score is not None and (previous is None or (score > previous if direction == 'higher' else score < previous))


def promotion_score(record, prior):
    if prior is not None and record.round_index == prior.best_round:
        return prior.median_score
    return record.eval_receipt.score


def beats_seed(score, seed):
    if seed is None:
        return score is not None
    return better_score(score, seed['score'], seed.get('direction', 'higher'))


def positive_triplet(scores, expected):
    return (positive_score(expected) and isinstance(scores, list) and len(scores) == 3 and all(map(positive_score, scores))
            and median(scores) == expected)


def confirmed_triplet(record: RoundRecord | dict, report: ConfirmationSummary, *, positive_only=True,
                      is_speedup_ratio=None) -> bool:
    """Match a parsed independent confirmation to its original passing, isolated round."""
    rd = vars(record) if isinstance(record, RoundRecord) else record
    receipt = rd.get('eval_receipt') or {}
    if isinstance(receipt, EvalReceipt):
        receipt = vars(receipt)
    ratio = is_ratio_metric(receipt.get('metric_name') or '', is_speedup_ratio)
    return (report.all_passed and report.requested_runs == 3
            and all(positive_score(score) if ratio and positive_only else score >= 0 and isfinite(score)
                    for score in report.scores)
            and report.run_id == rd.get('run_id') and report.best_round == rd.get('round_index')
            and receipt.get('all_passed') is True and receipt.get('isolated_judge') is True
            and report.best_candidate_sha256 == rd.get('candidate_sha256') == receipt.get('candidate_sha256')
            and report.evaluator_sha256 == receipt.get('evaluator_manifest_sha256'))


def historical_score(row):
    """Historical independent remeasurements predate the live receipt contract."""
    confirmation = row.get('confirmation') or {}
    if (not isinstance(confirmation, dict) or confirmation.get('provisional')
            or confirmation.get('kind') == 'in_round_confirm'):
        return None
    runs = confirmation.get('runs') or []
    if (not isinstance(runs, list) or len(runs) != 3 or confirmation.get('all_passed', True) is not True
            or any(confirmation.get(key, 3) != 3 for key in ('required_runs', 'completed_runs', 'passed_runs'))):
        return None
    scores = []
    case_count = row.get('total_cases') or len(row.get('cases') or ())
    candidates = [row.get('best_candidate_sha256'), row.get('candidate_sha256'),
                  confirmation.get('best_candidate_sha256'), confirmation.get('candidate_sha256')]
    best = row.get('best_round')
    if best is not None:
        candidates.extend(rd['candidate_sha256'] for rd in row.get('rounds') or ()
                          if rd.get('round_index') == best and rd.get('candidate_sha256'))
        if any(confirmation.get(key, best) != best for key in ('best_round', 'search_best_round')):
            return None
    for index, run in enumerate(runs, 1):
        if not isinstance(run, dict) or run.get('trial', index) != index or not positive_score(run.get('speedup')):
            return None
        passed = run.get('passed')
        count, total = run.get('passed_cases'), run.get('total_cases', case_count)
        if case_count and run.get('total_cases', case_count) != case_count:
            return None
        if total:
            case_count = total
        if run.get('candidate_sha256'):
            candidates.append(run['candidate_sha256'])
        if passed is False or count is not None and not (type(total) is int and total > 0 and type(count) is int and count == total):
            return None
        if passed is not True and count is None:
            return None
        scores.append(run['speedup'])
    measured = median(scores)
    try:
        identities = {require_sha256(value) for value in candidates if value is not None}
    except ContractError:
        return None
    if len(identities) > 1 or confirmation.get('scores', scores) != scores:
        return None
    published = confirmation.get('median_speedup', confirmation.get('median_score'))
    if positive_score(published) and isclose(measured, published, rel_tol=1e-9):
        return published
    return None


def validate_seed_median(summary: dict, *, is_speedup_ratio=None) -> dict:
    if not isinstance(summary, dict):
        raise ContractError('expected a seed median')
    required = {'run_id', 'round_offset', 'candidate_sha256', 'evaluator_manifest_sha256',
                'scores', 'median_score', 'direction', 'metric_name'}
    if (set(summary) != required or not isinstance(summary['run_id'], str) or not summary['run_id'].strip()
            or type(summary['round_offset']) is not int or summary['round_offset'] < 0
            or summary['direction'] not in ('higher', 'lower') or not isinstance(summary['metric_name'], str)
            or not summary['metric_name'].strip()):
        raise ContractError('invalid seed measurement identity')
    require_sha256(summary['candidate_sha256'], 'seed candidate')
    require_sha256(summary['evaluator_manifest_sha256'], 'seed evaluator')
    scores = summary['scores']
    if not isinstance(scores, list) or len(scores) != 3:
        raise ContractError('seed median requires three measurements')
    for value in [*scores, summary['median_score']]:
        require_finite_number(value, 'seed measurement')
        if value < 0:
            raise ContractError('negative seed measurement')
        if is_ratio_metric(summary['metric_name'], is_speedup_ratio) and value <= 0:
            raise ContractError('seed speedup must be positive')
    if summary['median_score'] != median(scores):
        raise ContractError('seed median differs from measurements')
    return summary


def archived_count(record: RoundRecord | dict, measurements) -> int | None:
    """Check an exported attempt against the original ledger; shifted display rows never match."""
    if not measurements:
        return None
    rd = record.to_dict() if isinstance(record, RoundRecord) else record
    if not isinstance(rd, dict):
        return None
    entry = measurements.get(rd.get('evidence_digest'))
    metrics, receipt = rd.get('metrics') or {}, rd.get('eval_receipt') or {}
    if (not isinstance(entry, dict) or 'promotion_required' in metrics or 'trial_receipts' in metrics
            or receipt.get('trial_digest') is not None):
        return None
    try:
        for value in (rd.get('evidence_digest'), entry.get('candidate_sha256'),
                      entry.get('evaluator_manifest_sha256'), entry.get('raw_report_sha256')):
            require_sha256(value)
    except ContractError:
        return None
    count = entry.get('eval_count')
    if (type(count) is not int or count < 0 or type(metrics.get('eval_count', count)) is not int
            or metrics.get('eval_count', count) != count
            or any(type(rd.get(k)) is not int or type(entry.get(k)) is not int or entry[k] < 1
                   for k in ('round_index', 'attempt'))
            or not isinstance(rd.get('run_id'), str) or not rd['run_id']
            or rd.get('item_key', rd.get('run_id')) != rd.get('run_id') or rd.get('status') != 'committed'
            or any(entry.get(k) != rd.get(k) for k in ('run_id', 'round_index', 'attempt', 'candidate_sha256'))
            or any(entry.get(k) != receipt.get(k) for k in (
                'candidate_sha256', 'evaluator_manifest_sha256', 'raw_report_sha256'))):
        return None
    return count


def archived_median(record: RoundRecord | dict, measurements) -> float | None:
    """A trusted export can identify the selected median without reconstructing its three scores."""
    if not measurements:
        return None
    rd = record.to_dict() if isinstance(record, RoundRecord) else record
    if archived_count(rd, measurements) != 3:
        return None
    receipt = rd['eval_receipt']
    score = measurements[rd['evidence_digest']].get('median_score')
    total = receipt.get('total_cases')
    metrics = rd.get('metrics') or {}
    if (not positive_score(score) or not positive_score(receipt.get('score')) or score != receipt['score']
            or metrics.get('eval_mode', 'champion_confirm') != 'champion_confirm'
            or receipt.get('isolated_judge') is not True or receipt.get('all_passed') is not True
            or type(total) is not int or total <= 0 or type(receipt.get('passed_cases')) is not int
            or receipt['passed_cases'] != total
            or receipt.get('direction') != 'higher' or receipt.get('metric_name') != 'weighted_harmonic_speedup'):
        return None
    entry = measurements[rd['evidence_digest']]
    scores = entry.get('trial_scores', metrics.get('trial_scores'))
    if scores is not None and (not positive_triplet(scores, score) or scores != metrics.get('trial_scores', scores)):
        return None
    return float(score)


def _scores(selected, trials, *, is_speedup_ratio=None):
    if not isinstance(trials, list) or len(trials) != 3:
        raise ContractError('promotion requires three trial receipts')
    seen = set()
    scores = []
    selected_found = False
    for data in trials:
        trial = EvalReceipt.from_dict(data)
        if trial.cases or trial.native_build is not None:
            raise ContractError('trial evidence must omit case and build details')
        if (trial.trial_digest is not None or not trial.all_passed or not trial.isolated_judge
                or not trial.total_cases or trial.passed_cases != trial.total_cases):
            raise ContractError('promotion requires passing isolated measurements')
        if require_finite_number(trial.score, 'trial score') < 0:
            raise ContractError('negative trial score')
        if is_ratio_metric(trial.metric_name, is_speedup_ratio) and not positive_score(trial.score):
            raise ContractError('promotion speedup must be positive')
        for key in ('candidate_sha256', 'evaluator_manifest_sha256', 'direction', 'metric_name',
                    'detected_language', 'passed_cases', 'total_cases'):
            if getattr(trial, key) != getattr(selected, key):
                raise ContractError(f'trial differs from selected receipt in {key}')
        # Identical deterministic reports are possible. Replaying the same receipt is not a trial.
        identity = (trial.raw_report_sha256, trial.evaluated_at)
        if identity in seen:
            raise ContractError('duplicate trial receipt')
        seen.add(identity)
        selected_found |= (identity == (selected.raw_report_sha256, selected.evaluated_at)
                           and trial.result_digest == selected.result_digest and trial.score == selected.score)
        scores.append(trial.score)
    if not (selected_found and selected.all_passed and selected.isolated_judge and selected.score == median(scores)):
        raise ContractError('selected receipt must be the measured median')
    return tuple(scores)


def bind_trials(receipt: EvalReceipt, trial_receipts: list[dict], *, is_speedup_ratio=None) -> EvalReceipt:
    """Bind the ordered, public trial receipts before computing the round digest."""
    _scores(receipt, trial_receipts, is_speedup_ratio=is_speedup_ratio)
    return replace(receipt, trial_digest=sha256_json(trial_receipts))


def round_confirmation(record: RoundRecord | dict, *, threshold=None,
                       is_speedup_ratio: bool | None = None) -> ConfirmationSummary | None:
    """Derive a summary from an original, unshifted round. A count or a list of scores is insufficient."""
    if isinstance(record, dict):
        metrics = record.get('metrics') or {}
        raw = record.get('eval_receipt') or {}
        if 'trial_receipts' not in metrics and raw.get('trial_digest') is None:
            return None
        receipt = EvalReceipt.from_dict(raw)
        run_id, index, candidate = record['run_id'], record['round_index'], record['candidate_sha256']
    else:
        metrics, receipt = record.metrics or {}, record.eval_receipt
        if 'trial_receipts' not in metrics and receipt.trial_digest is None:
            return None
        run_id, index, candidate = record.run_id, record.round_index, record.candidate_sha256
    trials = metrics.get('trial_receipts')
    if (metrics.get('eval_mode') != 'champion_confirm' or type(metrics.get('eval_count', 3)) is not int
            or not 3 <= metrics.get('eval_count', 3) <= 4
            or receipt.candidate_sha256 != candidate or receipt.trial_digest != sha256_json(trials)):
        raise ContractError('unbound or incomplete promotion trials')
    ratio = is_ratio_metric(receipt.metric_name, is_speedup_ratio)
    scores = _scores(receipt, trials, is_speedup_ratio=ratio)
    public_scores = metrics.get('trial_scores')
    if public_scores != list(scores) or any(type(s) not in (int, float) for s in public_scores):
        raise ContractError('trial scores differ from receipts')
    higher = receipt.direction == 'higher'
    if threshold is None and higher and ratio:
        threshold = 1.0
    meets = ConfirmationSummary.score_meets_threshold(receipt.score, threshold, receipt.direction)
    return ConfirmationSummary(
        run_id=run_id, best_round=index, best_candidate_sha256=candidate, requested_runs=3,
        completed_runs=3, passed_runs=3, all_passed=True, median_score=receipt.score, scores=scores,
        raw_report_sha256s=tuple(t['raw_report_sha256'] for t in trials),
        min_above_one=ratio and higher and min(scores) > 1, meets_threshold=meets, speedup_threshold=threshold,
        evaluator_sha256=receipt.evaluator_manifest_sha256, direction=receipt.direction)

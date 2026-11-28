"""From traces, labels and verdicts to a summary, and its printed form. No call, no file."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

from checks import CHECKS, UNSCORABLE_ERRORS, CheckResult, run_checks
from judge import JudgeVerdict
from metrics import (
    Confusion,
    Rate,
    check_rate,
    confusion,
    corrected_pass_rate,
    pass_all,
)
from pydantic import BaseModel
from records import Label, Run, RunHeader, Status, TurnTrace

from trip.config import PROJECT_ROOT
from trip.dataset import DatasetItem

MIN_LABELS = 20
MIN_FAIL_LABELS = 6


class CheckSummary(BaseModel):
    passed: int
    applicable: int
    not_applicable: int
    rate: float | None
    failures: dict[str, str]  # item ID -> reason


class JudgeRunSummary(BaseModel):
    applicable: int  # answers with a forecast to be held to
    judged: int
    passed: int
    raw_rate: float | None
    corrected_rate: float | None
    verdicts: dict[str, bool | None]  # item ID -> consistent; None: no usable verdict
    failures: dict[str, str]  # item ID -> critique


class ValidationSummary(BaseModel):
    labels: int
    unjudged: int  # left out of the matrix
    matrix: Confusion
    tpr: float | None
    tnr: float | None
    by_origin: dict[str, Confusion]  # perturbed negatives are easier to catch than natural ones


class Summary(BaseModel):
    """The result of one scoring, saved for later comparison with a baseline."""

    scored_at: datetime
    trace_file: str
    header: RunHeader
    judge_model: str | None  # the judge used for this scoring, None if skipped
    items: int
    traces: int
    warnings: list[str]
    unscorable: dict[str, str]  # item ID -> error type
    checks: dict[str, CheckSummary]
    without_forecast_written_by_model: int  # the others in no_invented_weather prove little
    pass_all_passed: int
    pass_all_total: int
    outcomes: dict[str, dict[str, Status]]  # item ID -> check -> status
    judge: JudgeRunSummary | None
    validation: ValidationSummary | None


def match_traces(run: Run, items: Sequence[DatasetItem]) -> list[tuple[TurnTrace, DatasetItem]]:
    """Each trace with its dataset item, in dataset order.

    Raises ValueError if a trace answers another question than the item now holds: scoring it
    against the new labels would give a meaningless number.
    """
    by_id = {trace.id: trace for trace in run.traces}
    if unknown := sorted(by_id.keys() - {item.id for item in items}):
        raise ValueError(f"traces without a dataset item: {', '.join(unknown)}")
    pairs = [(by_id[item.id], item) for item in items if item.id in by_id]
    for trace, item in pairs:
        if (trace.question, trace.today) != (item.q, item.today):
            raise ValueError(f"{item.id} changed in the dataset since the traces: regenerate them")
    return pairs


def build_summary(
    run: Run,
    items: Sequence[DatasetItem],
    *,
    scored_at: datetime,
    judge_model: str | None = None,
    run_verdicts: Mapping[str, JudgeVerdict | None] | None = None,
    labelled: Sequence[tuple[Label, JudgeVerdict | None]] | None = None,
    warnings: Sequence[str] = (),
) -> Summary:
    """`run_verdicts` (by item ID) and `labelled` are None when the judge was not run."""
    pairs = match_traces(run, items)
    results = {item.id: run_checks(trace, item) for trace, item in pairs}
    notes = list(warnings)
    expected = min(run.header.expected_traces, len(items))  # fewer items with --limit
    if len(run.traces) < expected:
        notes.append(f"interrupted run: {len(run.traces)} of {expected} traces")
    if missing := [item.id for item in items if item.id not in results]:
        notes.append(f"no trace for: {', '.join(missing)}")
    validation = None if labelled is None else _validation(labelled, notes)
    overall = pass_all([r.status for r in checks.values()] for checks in results.values())
    return Summary(
        scored_at=scored_at,
        trace_file=_from_project_root(run.path),
        header=run.header,
        judge_model=judge_model,
        items=len(items),
        traces=len(pairs),
        warnings=notes,
        unscorable={
            trace.id: trace.error.type
            for trace, _ in pairs
            if trace.error and trace.error.type in UNSCORABLE_ERRORS
        },
        checks={name: _check_summary(name, results) for name in CHECKS},
        without_forecast_written_by_model=sum(
            trace.generation is not None
            and results[trace.id]["no_invented_weather"].status != "not_applicable"
            for trace, _ in pairs
        ),
        pass_all_passed=overall.passed,
        pass_all_total=overall.total,
        outcomes={
            item_id: {name: result.status for name, result in checks.items()}
            for item_id, checks in results.items()
        },
        judge=None if run_verdicts is None else _judge_run(pairs, run_verdicts, validation),
        validation=validation,
    )


def _from_project_root(path: Path) -> str:
    """Relative inside the project: a saved summary should not name a local home directory."""
    inside = path.is_absolute() and path.is_relative_to(PROJECT_ROOT)
    return (path.relative_to(PROJECT_ROOT) if inside else path).as_posix()


def _check_summary(
    name: str, results: Mapping[str, Mapping[str, CheckResult]]
) -> CheckSummary:
    outcomes = {item_id: checks[name] for item_id, checks in results.items()}
    rate = check_rate(result.status for result in outcomes.values())
    return CheckSummary(
        passed=rate.passed,
        applicable=rate.total,
        not_applicable=len(outcomes) - rate.total,
        rate=rate.value,
        failures={i: r.reason for i, r in outcomes.items() if r.status == "fail"},
    )


def _validation(
    labelled: Sequence[tuple[Label, JudgeVerdict | None]], notes: list[str]
) -> ValidationSummary:
    judged = [(label, verdict) for label, verdict in labelled if verdict is not None]
    matrix = confusion((label.consistent, verdict.consistent) for label, verdict in judged)
    fails = sum(not label.consistent for label, _ in labelled)
    if len(labelled) < MIN_LABELS or fails < MIN_FAIL_LABELS:
        notes.append(
            f"judge validation too small: {len(labelled)} labels with {fails} fails, "
            f"need {MIN_LABELS} with {MIN_FAIL_LABELS}"
        )
    return ValidationSummary(
        labels=len(labelled),
        unjudged=len(labelled) - len(judged),
        matrix=matrix,
        tpr=matrix.tpr.value,
        tnr=matrix.tnr.value,
        by_origin={
            origin: confusion(
                (label.consistent, verdict.consistent)
                for label, verdict in judged
                if label.origin == origin
            )
            for origin in sorted({label.origin for label, _ in judged})
        },
    )


def _judge_run(
    pairs: Sequence[tuple[TurnTrace, DatasetItem]],
    verdicts: Mapping[str, JudgeVerdict | None],
    validation: ValidationSummary | None,
) -> JudgeRunSummary:
    applicable = [trace.id for trace, _ in pairs if trace.judge_case() is not None]
    found = {item_id: verdicts.get(item_id) for item_id in applicable}
    judged = {item_id: v for item_id, v in found.items() if v is not None}
    raw = Rate(sum(v.consistent for v in judged.values()), len(judged))
    corrected = None
    if validation:
        corrected = corrected_pass_rate(raw.value, validation.tpr, validation.tnr)
    return JudgeRunSummary(
        applicable=len(applicable),
        judged=raw.total,
        passed=raw.passed,
        raw_rate=raw.value,
        corrected_rate=corrected,
        verdicts={i: None if v is None else v.consistent for i, v in found.items()},
        failures={i: v.critique for i, v in judged.items() if not v.consistent},
    )


def render(summary: Summary) -> str:
    header = summary.header
    dirty = " (uncommitted changes)" if header.git_dirty else ""
    lines = [
        f"SHA {header.git_sha}{dirty}, traces generated {header.created_at:%Y-%m-%d %H:%M}",
        (
            f"generator {header.generator_model} | extraction {header.extraction_model}, "
            f"{header.extraction_variant} | judge {summary.judge_model or 'skipped'}"
        ),
        f"trace file {summary.trace_file}: {summary.traces}/{summary.items} items",
        *(f"WARNING: {warning}" for warning in summary.warnings),
    ]
    if summary.unscorable:
        listed = ", ".join(f"{i} ({error})" for i, error in summary.unscorable.items())
        lines.append(f"unscorable, left out of every rate: {listed}")

    lines += ["", f"{'check':<22} {'pass/applicable':>15} {'%':>5} {'n/a':>5}"]
    for name, check in summary.checks.items():
        lines.append(
            f"{name:<22} {f'{check.passed}/{check.applicable}':>15} "
            f"{_percent(check.rate):>5} {check.not_applicable:>5}"
        )
    without = summary.checks["no_invented_weather"].applicable
    lines.append(
        f"no_invented_weather: the model wrote {summary.without_forecast_written_by_model} "
        f"of the {without} applicable answers, code wrote the rest"
    )
    overall = Rate(summary.pass_all_passed, summary.pass_all_total)
    lines.append(
        f"pass-all (every applicable code check): {overall.passed}/{overall.total} "
        f"{_percent(overall.value)}"
    )
    lines += ["", *_judge_lines(summary.judge, summary.validation)]
    lines += ["", *_failure_lines(summary)]
    return "\n".join(lines)


def _judge_lines(
    judge: JudgeRunSummary | None, validation: ValidationSummary | None
) -> list[str]:
    if judge is None:
        return ["Judge: skipped"]
    lines = [
        (
            f"Judge on the run: raw pass rate {judge.passed}/{judge.judged} "
            f"{_percent(judge.raw_rate)} | corrected {_percent(judge.corrected_rate)} | "
            f"without a verdict: {judge.applicable - judge.judged}"
        )
    ]
    if validation is None:
        return [*lines, "Judge validation: n/a (no label)"]
    matrix = validation.matrix
    lines += [
        (
            f"Judge validation on {validation.labels} labels (positive = consistent, "
            f"without a verdict: {validation.unjudged})"
        ),
        f"  TPR {_ratio(matrix.tpr)} | TNR {_ratio(matrix.tnr)}",
        f"  {'':<12} {'judge pass':>10} {'judge fail':>10}",
        f"  {'human pass':<12} {matrix.tp:>10} {matrix.fn:>10}",
        f"  {'human fail':<12} {matrix.fp:>10} {matrix.tn:>10}",
    ]
    for origin, part in validation.by_origin.items():
        lines.append(f"  {origin} labels: TPR {_ratio(part.tpr)} | TNR {_ratio(part.tnr)}")
    return lines


def _failure_lines(summary: Summary) -> list[str]:
    failures = {name: check.failures for name, check in summary.checks.items()}
    if summary.judge:
        failures["judge"] = summary.judge.failures
    if not any(failures.values()):
        return ["No failing trace."]
    lines = [
        (
            "Failing traces, to open with: uv run python evals/review_traces.py "
            f"--from-traces {summary.trace_file} --id <id> ..."
        )
    ]
    for name, found in failures.items():
        if found:
            lines.append(f"  {name}: {' '.join(found)}")
            lines += [f"    {item_id}: {_one_line(reason)}" for item_id, reason in found.items()]
    return lines


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def _ratio(rate: Rate) -> str:
    return f"{rate.passed}/{rate.total} {_percent(rate.value)}"


def _one_line(text: str, width: int = 140) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"

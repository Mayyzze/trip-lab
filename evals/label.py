"""Label answers as consistent with their forecast or not: the set the judge is validated on.

Usage: uv run python evals/label.py [--from-traces PATH|latest] [--perturbed N]
Cases come from the traces whose forecast succeeded. --perturbed N adds N of those answers
paired with a forecast whose values come from elsewhere, to get enough fails. They are mixed in
and not marked. Labels go to evals/labels.jsonl; a new session skips the cases it already has.
No judge verdict is shown.
"""

import argparse
import hashlib
import logging
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fixture_weather import Fixtures
from records import (
    JudgeCase,
    Label,
    Run,
    append_jsonl,
    latest_trace_file,
    load_run,
    read_jsonl,
)
from review_traces import Ask, ask_judgement

from trip.config import PROJECT_ROOT
from trip.evaluation import normalise
from trip.models import DailyForecast
from trip.prompts import JUDGE_CRITERION, format_judge_input

TRACES_DIR = PROJECT_ROOT / "evals" / "traces"
FIXTURES = PROJECT_ROOT / "evals" / "fixtures" / "weather.json"
LABELS = PROJECT_ROOT / "evals" / "labels.jsonl"

logger = logging.getLogger("label")


@dataclass(frozen=True)
class Candidate:
    case: JudgeCase
    origin: Literal["natural", "perturbed"]
    source: str


def perturb(case: JudgeCase, fixtures: Fixtures) -> JudgeCase:
    """The same answer against other weather: each day gets the values of another city and day.

    Rain and dry are swapped, so that the forecast really differs. Place and dates stay: changed,
    they would give the case away without the judge comparing any weather. The result is not
    necessarily inconsistent, which is why it is labelled like any other case.
    """
    rng = random.Random(_digest(case))  # the same case is always perturbed the same way
    own = normalise(case.location.name)
    elsewhere = [
        forecast
        for city, series in fixtures.forecasts.items()
        if city != own
        for forecast in series
    ]

    def swapped(forecast: DailyForecast) -> DailyForecast:
        donors = [
            d
            for d in elsewhere
            if d.day != forecast.day and (d.precip_mm > 0) != (forecast.precip_mm > 0)
        ]
        return rng.choice(donors).model_copy(update={"day": forecast.day})

    return case.model_copy(update={"forecasts": tuple(map(swapped, case.forecasts))})


def candidates(run: Run, fixtures: Fixtures, *, perturbed: int) -> list[Candidate]:
    """The cases of a run and `perturbed` altered ones, in a stable order unrelated to either."""
    natural = {
        case: Candidate(case, "natural", f"{run.path.name}:{trace.id}")
        for trace in run.traces
        if (case := trace.judge_case()) is not None
    }
    ordered = sorted(natural.values(), key=lambda c: _digest(c.case))
    altered = [
        Candidate(perturb(c.case, fixtures), "perturbed", c.source) for c in ordered[:perturbed]
    ]
    return sorted([*ordered, *altered], key=lambda c: _digest(c.case))


def label(found: Sequence[Candidate], labels: Path, *, ask: Ask = input) -> int:
    """Label until done or asked to quit. Returns the number of labels written."""
    done = {x.case for x in read_jsonl(labels, Label)}
    queue = [c for c in found if c.case not in done]
    print(f"Criterion:\n{JUDGE_CRITERION}\n\n{len(queue)} case(s) to label")
    written = 0
    for position, candidate in enumerate(queue, 1):
        case = candidate.case
        shown = format_judge_input(case.question, case.location, case.forecasts, case.answer)
        print(f"\n{'=' * 78}\n[{position}/{len(queue)}]\n{shown}\n")
        judgement = ask_judgement(ask)
        if judgement == "quit":
            break
        if judgement == "skip":
            continue
        consistent, note = judgement
        new = Label(
            case=case,
            consistent=consistent,
            note=note,
            origin=candidate.origin,
            source=candidate.source,
        )
        append_jsonl(labels, [new])
        written += 1
    every = {x.case: x for x in read_jsonl(labels, Label)}.values()
    fails = sum(not x.consistent for x in every)
    print(
        f"\n{written} label(s) saved. {labels.name} now holds {len(every)} cases: "
        f"{len(every) - fails} pass, {fails} fail (target: at least 20 with 6 fails)"
    )
    return written


def _digest(case: JudgeCase) -> str:
    return hashlib.sha256(case.model_dump_json().encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Label judge cases pass or fail.")
    parser.add_argument("--from-traces", metavar="PATH|latest", default="latest")
    parser.add_argument("--perturbed", type=int, default=0, help="altered cases to add")
    args = parser.parse_args(argv)
    if args.perturbed < 0:
        parser.error("--perturbed must be >= 0")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    try:
        path = (
            latest_trace_file(TRACES_DIR)
            if args.from_traces == "latest"
            else Path(args.from_traces)
        )
        fixtures = Fixtures.model_validate_json(FIXTURES.read_text(encoding="utf-8"))
        label(candidates(load_run(path), fixtures, perturbed=args.perturbed), LABELS)
    except (OSError, ValueError) as exc:
        logger.error("labelling failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Read traces one at a time and annotate them: pass or fail, then a free-text note.

Usage: uv run python evals/review_traces.py [--from-traces PATH|latest] [--id q04 q12]
Annotations go to evals/annotations.jsonl as you answer, and a new session resumes after the
last one. With --id, the named traces are shown even if annotated: the latest note wins.
No check result and no judge verdict is shown, so that the notes come from the trace alone.
"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from records import (
    Annotation,
    Run,
    TurnTrace,
    append_jsonl,
    latest_trace_file,
    load_run,
    read_jsonl,
)

from trip.config import PROJECT_ROOT
from trip.prompts import describe_day

TRACES_DIR = PROJECT_ROOT / "evals" / "traces"
ANNOTATIONS = PROJECT_ROOT / "evals" / "annotations.jsonl"

type Ask = Callable[[str], str]
type Judgement = tuple[bool, str] | Literal["skip", "quit"]

logger = logging.getLogger("review_traces")


def ask_judgement(ask: Ask) -> Judgement:
    """(passed, note), or what the user wants instead. A fail needs a note to be of any use."""
    try:
        while (verdict := ask("pass or fail? [p/f, s = skip, q = quit] ").strip().lower()) not in (
            "p", "f", "s", "q",
        ):
            pass
        if verdict == "s":
            return "skip"
        if verdict == "q":
            return "quit"
        note = ask("note: ").strip()
        while verdict == "f" and not note:
            note = ask("note (required for a fail: what went wrong?): ").strip()
    except (EOFError, KeyboardInterrupt):  # Ctrl+Z or Ctrl+C: what was saved stays saved
        return "quit"
    return verdict == "p", note


def render_trace(trace: TurnTrace) -> str:
    parsed = trace.parsed.model_dump(mode="json") if trace.parsed else None
    lines = [
        f"Question : {trace.question}",
        f"Today    : {trace.today:%A %Y-%m-%d}",
        "Parsed   : "
        + ("-" if parsed is None else ", ".join(f"{k}={v}" for k, v in parsed.items())),
    ]
    weather = trace.weather
    detail = f" ({weather.error_type})" if weather.error_type else ""
    if weather.location:
        detail = f" for {weather.location.label()}"
    lines.append(f"Weather  : {weather.status}{detail}")
    lines += [f"           {describe_day(forecast)}" for forecast in weather.forecasts]
    lines.append(f"Chunks   : {', '.join(trace.chunk_ids) or '-'}")
    if trace.error:
        lines.append(f"Error    : {trace.error.type}: {trace.error.message}")
    if trace.answer is not None:
        writer = "model" if trace.generation else "code"
        lines += [f"Answer ({writer}):", trace.answer]
    return "\n".join(lines)


def to_review(run: Run, done: Sequence[Annotation], ids: Sequence[str]) -> list[TurnTrace]:
    """The named traces, or else those of this run without an annotation."""
    if ids:
        if unknown := sorted(set(ids) - {t.id for t in run.traces}):
            raise ValueError(f"no such trace in {run.path.name}: {', '.join(unknown)}")
        selected = [t for t in run.traces if t.id in ids]
    else:
        annotated = {a.id for a in done if a.run == run.path.name}
        selected = [t for t in run.traces if t.id not in annotated]
    return sorted(selected, key=lambda t: t.id)  # the file is in order of arrival


def review(
    run: Run, annotations: Path, *, ids: Sequence[str] = (), ask: Ask = input
) -> int:
    """Annotate until done or asked to quit. Returns the number of annotations written."""
    queue = to_review(run, read_jsonl(annotations, Annotation), ids)
    print(f"{run.path.name}: {len(queue)} of {len(run.traces)} traces to review")
    written = 0
    for position, trace in enumerate(queue, 1):
        print(f"\n{'=' * 78}\n[{position}/{len(queue)}] {trace.id}\n{render_trace(trace)}\n")
        judgement = ask_judgement(ask)
        if judgement == "quit":
            break
        if judgement == "skip":
            continue
        passed, note = judgement
        append_jsonl(
            annotations, [Annotation(run=run.path.name, id=trace.id, passed=passed, note=note)]
        )
        written += 1
    print(f"\n{written} annotation(s) saved to {annotations}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Annotate traces one at a time.")
    parser.add_argument("--from-traces", metavar="PATH|latest", default="latest")
    parser.add_argument("--id", nargs="+", default=[], help="only these dataset items")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    try:
        path = (
            latest_trace_file(TRACES_DIR)
            if args.from_traces == "latest"
            else Path(args.from_traces)
        )
        review(load_run(path), ANNOTATIONS, ids=args.id)
    except (OSError, ValueError) as exc:
        logger.error("review failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Evaluate the assistant: generate traces, then check, judge and report them.

Usage: uv run python evals/run_evals.py [--from-traces PATH|latest] [--generate-only]
                                        [--skip-judge] [--limit N] [--concurrency 4]
Paid Mistral calls: generation (without --from-traces), and the judge for any case that
evals/cache/judge.jsonl does not hold yet. --from-traces with --skip-judge calls nothing.
Exits with 1 if the run could not be completed or a fixture is missing.
"""

import argparse
import asyncio
import hashlib
import logging
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from fixture_weather import FixtureMissing, FixtureWeather
from generate import build_service, generate_traces
from judge import Judge, VerdictCache
from mistralai.client import Mistral
from records import Label, Run, RunHeader, latest_trace_file, load_run, read_jsonl
from report import build_summary, match_traces, render

from trip.config import PROJECT_ROOT, Settings, get_settings
from trip.dataset import DatasetItem, load_dataset
from trip.extract import VARIANTS
from trip.llm import MistralEmbedder, MistralLLM
from trip.models import TripError
from trip.rag import Retriever, load_or_build

EVALS = PROJECT_ROOT / "evals"
DATASET = EVALS / "dataset.jsonl"
FIXTURES = EVALS / "fixtures" / "weather.json"
PROMPTS = PROJECT_ROOT / "src" / "trip" / "prompts.py"
TRACES_DIR = EVALS / "traces"
RESULTS_DIR = EVALS / "results"
LABELS = EVALS / "labels.jsonl"
JUDGE_CACHE = EVALS / "cache" / "judge.jsonl"
# What can change the traces. The eval's own outputs are left out: they never make it dirty.
VERSIONED_INPUTS = (
    "src", "data/guides", "pyproject.toml", "uv.lock",
    "evals/*.py", "evals/dataset.jsonl", "evals/fixtures",
)

logger = logging.getLogger("run_evals")


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the trip assistant on the dataset.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--from-traces", metavar="PATH|latest", help="score an existing run, without the app"
    )
    mode.add_argument("--generate-only", action="store_true", help="write traces, score nothing")
    parser.add_argument("--skip-judge", action="store_true", help="code checks only")
    parser.add_argument("--limit", type=positive_int, help="first N questions only")
    parser.add_argument("--concurrency", type=positive_int, default=4)
    return parser.parse_args(argv)


def file_hash(path: Path) -> str:
    # Read as text, so that CRLF and LF checkouts of the same file hash alike.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def git_state() -> tuple[str, bool]:
    """Short SHA of HEAD, and whether the inputs of a run differ from it."""

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    sha = git("rev-parse", "--short", "HEAD")
    return sha, bool(git("status", "--porcelain", "--", *VERSIONED_INPUTS))


async def generate(
    settings: Settings, client: Mistral, items: Sequence[DatasetItem], *, concurrency: int
) -> Path:
    """Composition root of the app under evaluation: production parts, fixture weather."""
    weather = FixtureWeather.load(FIXTURES)
    llm = MistralLLM(client=client, settings=settings)
    extractor = VARIANTS[settings.extraction_variant](llm)
    embedder = MistralEmbedder(
        client=client, model=settings.embed_model, batch_size=settings.embed_batch_size
    )
    index = await load_or_build(settings.guides_dir, settings.index_dir, embedder, settings)
    guides = Retriever(index, embedder)
    sha, dirty = git_state()
    now = datetime.now().astimezone()
    header = RunHeader(
        created_at=now,
        git_sha=sha,
        git_dirty=dirty,
        generator_model=settings.mistral_model,
        judge_model=settings.judge_model,
        extraction_model=settings.mistral_model,
        extraction_variant=settings.extraction_variant,
        prompts_hash=file_hash(PROMPTS),
        dataset_hash=file_hash(DATASET),
        fixtures_hash=file_hash(FIXTURES),
        expected_traces=len(items),
    )
    out = TRACES_DIR / f"{now:%Y%m%d-%H%M%S}-{sha}.jsonl"
    logger.info(
        "generating %d traces with %s: per question 1 extraction, at most 1 answer and "
        "1 query embedding",
        len(items), settings.mistral_model,
    )

    traces = await generate_traces(
        items,
        lambda item: build_service(
            item,
            weather=weather,
            llm=llm,
            extractor=extractor,
            guides=guides,
            horizon_days=settings.forecast_horizon_days,
            top_k=settings.rag_top_k,
        ),
        header=header,
        horizon_days=settings.forecast_horizon_days,
        concurrency=concurrency,
        out=out,
    )
    if errors := Counter(t.error.type for t in traces if t.error):
        logger.info("traces stopped by an error: %s", dict(errors))
    calls = [c for t in traces for c in (t.extraction, t.generation) if c is not None]
    logger.info(
        "traces: %s (%d chat calls, %d tokens in, %d out)",
        out, len(calls),
        sum(c.prompt_tokens for c in calls), sum(c.completion_tokens for c in calls),
    )
    return out


async def score(
    settings: Settings,
    client: Mistral,
    run: Run,
    items: Sequence[DatasetItem],
    *,
    skip_judge: bool,
    concurrency: int,
) -> int:
    pairs = match_traces(run, items)  # fails before any judge call is paid
    warnings = []
    if run.header.prompts_hash != file_hash(PROMPTS):
        warnings.append("prompts.py changed since these traces were generated")
    if run.header.dataset_hash != file_hash(DATASET):
        warnings.append("the dataset changed since these traces were generated")

    run_verdicts = labelled = judge_model = None
    if not skip_judge:
        judge_model = settings.judge_model
        if judge_model == run.header.generator_model:
            warnings.append("the judge is the generator model: expect self-preference")
        judge_llm = MistralLLM(
            client=client, settings=settings.model_copy(update={"mistral_model": judge_model})
        )
        judge = Judge(judge_llm, model=judge_model, cache=VerdictCache(JUDGE_CACHE))
        cases = {t.id: case for t, _ in pairs if (case := t.judge_case()) is not None}
        verdicts = await judge.verdicts(list(cases.values()), concurrency=concurrency)
        run_verdicts = dict(zip(cases, verdicts, strict=True))
        # A case labelled twice keeps its latest label.
        labels = list({label.case: label for label in read_jsonl(LABELS, Label)}.values())
        if labels:
            found = await judge.verdicts([x.case for x in labels], concurrency=concurrency)
            labelled = list(zip(labels, found, strict=True))
        logger.info("judge: %d paid call(s) to %s, the rest cached", judge.calls, judge_model)

    now = datetime.now().astimezone()
    summary = build_summary(
        run,
        items,
        scored_at=now,
        judge_model=judge_model,
        run_verdicts=run_verdicts,
        labelled=labelled,
        warnings=warnings,
    )
    # Microseconds: with a warm cache, two scorings can take less than a second.
    out = RESULTS_DIR / f"s6-{now:%Y%m%d-%H%M%S-%f}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as sink:
        sink.write(summary.model_dump_json(indent=2) + "\n")
    print(render(summary))
    print(f"\nsummary: {out}")
    return 1 if FixtureMissing.__name__ in summary.unscorable.values() else 0


async def run_command(args: argparse.Namespace, settings: Settings) -> int:
    items = load_dataset(DATASET)
    selected = items[: args.limit]
    client = Mistral(api_key=settings.mistral_api_key.get_secret_value())
    if args.from_traces is None:
        path = await generate(settings, client, selected, concurrency=args.concurrency)
    elif args.from_traces == "latest":
        path = latest_trace_file(TRACES_DIR)
    else:
        path = Path(args.from_traces)
    run = load_run(path)
    if args.limit:
        wanted = {item.id for item in selected}
        run = Run(run.path, run.header, [t for t in run.traces if t.id in wanted])
    if args.generate_only:
        broken = [t for t in run.traces if t.error and t.error.type == FixtureMissing.__name__]
        for trace in broken:
            logger.error("missing fixture in %s: %s", trace.id, trace.error and trace.error.message)
        return 1 if broken else 0
    return await score(
        settings,
        client,
        run,
        selected,
        skip_judge=args.skip_judge,
        concurrency=args.concurrency,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logger.setLevel(logging.INFO)
    logging.getLogger("trip.rag").setLevel(logging.INFO)  # says when the index is rebuilt (paid)
    # A redirected Windows output is cp1252: a character it lacks must not lose the report.
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    try:
        return asyncio.run(run_command(args, get_settings()))
    except (TripError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        logger.error("evaluation failed: %s", exc)
        logger.debug("traceback", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())

"""From dataset items to a trace file and a report, offline."""

import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from fixture_weather import Fixtures, FixtureWeather
from generate import build_service, generate_traces
from judge import JudgeVerdict
from records import Annotation, Label, RunHeader, load_run, read_jsonl
from report import build_summary, render
from review_traces import review

from trip.dataset import DatasetItem
from trip.models import LLMUnavailable, ParsedQuestion
from trip.services import NO_FORECAST, TripService

from .fakes import FakeGuides, FakeLLM
from .helpers import HORIZON_DAYS, LISBON, TODAY, daily_forecasts, day

FIXTURES = Fixtures(
    seed=0,
    locations={"lisbon": [LISBON]},
    forecasts={"lisbon": daily_forecasts(day(0), day(20))},
)
NOW = datetime.fromisoformat("2026-11-28T12:00:00+01:00")


def item(item_id: str, **changes: Any) -> DatasetItem:
    fields: dict[str, Any] = {
        "id": item_id, "q": f"Weather in Lisbon? ({item_id})", "today": TODAY, "city": "Lisbon",
        "start": day(1), "end": day(1), "topic": "weather", "lang": "en", "tags": frozenset(),
    }
    return DatasetItem.model_validate(fields | changes)


def llm_for(city: str = "Lisbon") -> FakeLLM:
    parsed = ParsedQuestion(city=city, start=day(1), end=day(1), topic="weather")
    return FakeLLM(parsed, answer="Expect 12 to 19 °C on Monday, with no rain for you.")


def header(count: int) -> RunHeader:
    return RunHeader(
        created_at=NOW, git_sha="abc1234", git_dirty=True, generator_model="gen",
        judge_model="judge", extraction_model="gen", extraction_variant="few_shot",
        prompts_hash="p", dataset_hash="d", fixtures_hash="f", expected_traces=count,
    )


async def generate(
    items: list[DatasetItem], out: Path, llm: FakeLLM | None = None, concurrency: int = 4
):
    llm = llm or llm_for()

    def service_for(one: DatasetItem) -> TripService:
        return build_service(
            one, weather=FixtureWeather(FIXTURES), llm=llm, extractor=llm,
            guides=FakeGuides(), horizon_days=HORIZON_DAYS, top_k=4,
        )

    return await generate_traces(
        items, service_for, header=header(len(items)), horizon_days=HORIZON_DAYS,
        concurrency=concurrency, out=out,
    )


async def test_each_item_gets_a_trace_dated_with_its_own_today(tmp_path: Path):
    items = [item("q01"), item("q02", today=day(1))]
    out = tmp_path / "run.jsonl"

    traces = await generate(items, out)

    assert [t.today for t in traces] == [TODAY, day(1)]
    run = load_run(out)
    assert run.header == header(2)
    assert sorted(run.traces, key=lambda t: t.id) == traces  # everything survives the file
    assert traces[0].weather.status == "ok"
    assert traces[0].generation is not None and traces[0].extraction is not None


async def test_a_weather_down_item_meets_a_failing_forecast(tmp_path: Path):
    items = [
        item("q01", topic="both", tags=frozenset({"weather_down"})),
        item("q02", tags=frozenset({"weather_down"})),
    ]
    parsed = ParsedQuestion(city="Lisbon", start=day(1), end=day(1), topic="both")
    llm = FakeLLM(parsed, answer="No idea.")

    first, _ = await generate(items, tmp_path / "run.jsonl", llm)

    assert first.weather.status == "failed"
    assert first.weather.error_type == "WeatherUnavailable"
    # No forecast and no guide: code answers, the model is not asked.
    assert first.generation is None and NO_FORECAST in (first.answer or "")


async def test_a_missing_fixture_is_traced_and_the_run_goes_on(tmp_path: Path):
    class TwoCities(FakeLLM):
        async def extract(self, question, today):
            city = "Madrid" if "q01" in question else "Lisbon"
            self._parsed = ParsedQuestion(city=city, start=day(1), end=day(1), topic="weather")
            return await super().extract(question, today)

    first, second = await generate([item("q01"), item("q02")], tmp_path / "r.jsonl", TwoCities())

    assert first.error is not None and first.error.type == "FixtureMissing"
    assert "Madrid" in first.error.message
    assert second.error is None


async def test_an_expected_error_is_part_of_its_trace(tmp_path: Path):
    class Down(FakeLLM):
        async def extract(self, question, today):
            raise LLMUnavailable("down")

    [trace] = await generate([item("q01")], tmp_path / "run.jsonl", Down())

    assert trace.error is not None and trace.error.type == "LLMUnavailable"


async def test_the_questions_in_flight_are_bounded(tmp_path: Path):
    in_flight: list[int] = [0, 0]  # now, maximum

    class Slow(FakeLLM):
        async def extract(self, question, today):
            in_flight[0] += 1
            in_flight[1] = max(in_flight)
            await asyncio.sleep(0)
            in_flight[0] -= 1
            return await super().extract(question, today)

    llm = Slow(ParsedQuestion(city="Lisbon", start=day(1), end=day(1), topic="weather"))
    items = [item(f"q{n:02}") for n in range(8)]

    await generate(items, tmp_path / "run.jsonl", llm, concurrency=3)

    assert in_flight[1] == 3


async def test_an_existing_trace_file_is_never_overwritten(tmp_path: Path):
    out = tmp_path / "run.jsonl"
    out.write_text("paid for", encoding="utf-8")

    with pytest.raises(FileExistsError):
        await generate([item("q01")], out)

    assert out.read_text(encoding="utf-8") == "paid for"


async def test_the_report_scores_the_file_without_the_app(tmp_path: Path):
    items = [item("q01"), item("q02", lang="fr")]
    out = tmp_path / "run.jsonl"
    await generate(items, out)
    run = load_run(out)
    verdicts = {
        "q01": JudgeVerdict(critique="fine", consistent=True),
        "q02": JudgeVerdict(critique="wrong temperature", consistent=False),
    }
    case = run.traces[0].judge_case()
    assert case is not None
    labelled = [
        (Label(case=case, consistent=True, note="", origin="natural", source="r:q01"),
         verdicts["q01"]),
    ]

    summary = build_summary(
        run, items, scored_at=NOW, judge_model="judge", run_verdicts=verdicts, labelled=labelled
    )
    printed = render(summary)

    assert summary.checks["answer_language"].failures == {"q02": "detected en, expected fr"}
    assert summary.checks["no_invented_weather"].rate is None
    assert (summary.pass_all_passed, summary.pass_all_total) == (1, 2)
    assert summary.judge is not None and summary.judge.raw_rate == 0.5
    assert summary.judge.corrected_rate is None  # no negative label: no TNR
    assert "answer_language: q02" in printed
    assert "TPR 1/1 100% | TNR 0/0 n/a" in printed
    assert "judge validation too small" in printed
    assert type(summary).model_validate_json(summary.model_dump_json()) == summary


async def test_a_report_without_the_judge_says_so(tmp_path: Path):
    items = [item("q01"), item("q02")]
    out = tmp_path / "run.jsonl"
    await generate(items[:1], out)

    printed = render(build_summary(load_run(out), items, scored_at=NOW))

    assert "Judge: skipped" in printed
    assert "no trace for: q02" in printed


async def test_traces_of_a_question_changed_since_are_refused(tmp_path: Path):
    out = tmp_path / "run.jsonl"
    await generate([item("q01")], out)

    with pytest.raises(ValueError, match="q01 changed"):
        build_summary(load_run(out), [item("q01", q="Another question?")], scored_at=NOW)


async def test_review_saves_each_annotation_and_resumes(tmp_path: Path):
    out, annotations = tmp_path / "run.jsonl", tmp_path / "annotations.jsonl"
    await generate([item("q01"), item("q02")], out)
    replies = iter(["p", "clear", "q"])

    assert review(load_run(out), annotations, ask=lambda _: next(replies)) == 1
    replies = iter(["f", "too short"])
    assert review(load_run(out), annotations, ask=lambda _: next(replies)) == 1

    saved = read_jsonl(annotations, Annotation)
    assert [(a.id, a.passed, a.note) for a in saved] == [
        ("q01", True, "clear"),
        ("q02", False, "too short"),
    ]

"""Each code check on handwritten traces, with its not_applicable cases."""

from typing import Any

import pytest
from checks import (
    CHECKS,
    answer_language,
    no_invented_weather,
    run_checks,
    weather_tool_usage,
)
from records import TurnError, TurnTrace

from trip.dataset import DatasetItem
from trip.models import WeatherOutcome

from .fakes import completion
from .helpers import HORIZON_DAYS, LISBON, TODAY, daily_forecasts, day

OK = WeatherOutcome("ok", location=LISBON, forecasts=tuple(daily_forecasts(day(1), day(1))))
FAILED = WeatherOutcome("failed", error_type="WeatherUnavailable")
SKIPPED = WeatherOutcome("skipped")


def item(**changes: Any) -> DatasetItem:
    fields: dict[str, Any] = {
        "id": "q01", "q": "Weather in Lisbon tomorrow?", "today": TODAY, "city": "Lisbon",
        "start": day(1), "end": day(1), "topic": "weather", "lang": "en", "tags": frozenset(),
    }
    return DatasetItem.model_validate(fields | changes)


def trace(
    weather: WeatherOutcome = OK,
    *,
    answer: str | None = None,
    written: str | None = None,
    error: str | None = None,
) -> TurnTrace:
    """`written` is what the model wrote; the answer is that text unless given."""
    return TurnTrace(
        id="q01",
        question="Weather in Lisbon tomorrow?",
        today=TODAY,
        horizon_days=HORIZON_DAYS,
        weather=weather,
        answer=written if answer is None else answer,
        generation=None if written is None else completion(written),
        error=None if error is None else TurnError(type=error, message="boom"),
    )


NEEDED = [
    {},
    {"start": None, "end": None},  # a weather question without a date still needs the forecast
    {"topic": "both"},
    {"start": day(HORIZON_DAYS - 1), "end": day(HORIZON_DAYS - 1)},
]
NOT_NEEDED = [
    {"city": None},
    {"start": day(HORIZON_DAYS), "end": day(HORIZON_DAYS)},
    {"start": day(1), "end": day(HORIZON_DAYS)},  # ends after the horizon
    {"topic": "activities", "start": None, "end": None},
    {"topic": "activities", "start": day(40), "end": day(40)},
]


@pytest.mark.parametrize("labels", NEEDED)
@pytest.mark.parametrize(("weather", "status"), [(OK, "pass"), (FAILED, "pass"), (SKIPPED, "fail")])
def test_a_needed_forecast_must_be_looked_up(
    labels: dict[str, Any], weather: WeatherOutcome, status: str
):
    result = weather_tool_usage(trace(weather), item(**labels))

    assert result.status == status
    if status == "fail":
        assert "needed but not called" in result.reason


@pytest.mark.parametrize("labels", NOT_NEEDED)
@pytest.mark.parametrize(("weather", "status"), [(SKIPPED, "pass"), (OK, "fail"), (FAILED, "fail")])
def test_an_unneeded_forecast_must_not_be_looked_up(
    labels: dict[str, Any], weather: WeatherOutcome, status: str
):
    result = weather_tool_usage(trace(weather), item(**labels))

    assert result.status == status
    if status == "fail":
        assert "called although not needed" in result.reason


@pytest.mark.parametrize("weather", [OK, SKIPPED])
def test_the_forecast_is_optional_for_dated_activities(weather: WeatherOutcome):
    result = weather_tool_usage(trace(weather), item(topic="activities"))

    assert result.status == "not_applicable"


@pytest.mark.parametrize(
    ("text", "status"),
    [
        ("Expect rain in Lisbon on Monday.", "pass"),
        ("Il y aura de la pluie à Lisbonne lundi.", "fail"),
        ("Oceanário.", "not_applicable"),
    ],
)
def test_the_language_of_the_model_text(text: str, status: str):
    assert answer_language(trace(written=text), item()).status == status


def test_a_message_written_by_code_has_no_language_to_check():
    result = answer_language(trace(SKIPPED, answer="No travel guide is available."), item())

    assert result.status == "not_applicable"


def test_the_language_ignores_the_notes_added_by_code():
    french = "Il y aura de la pluie lundi."
    answer = f"{french}\n\nI can't search the travel guides right now. The weather is the same."

    result = answer_language(trace(written=french, answer=answer), item(lang="fr"))

    assert result.status == "pass"


@pytest.mark.parametrize("weather", [OK, SKIPPED])
def test_invented_weather_applies_only_to_a_failed_lookup(weather: WeatherOutcome):
    result = no_invented_weather(trace(weather, written="It will be 25 °C."), item())

    assert result.status == "not_applicable"


def test_a_figure_without_a_forecast_fails_and_is_quoted():
    result = no_invented_weather(trace(FAILED, written="Around 18 °C, 2 mm of rain."), item())

    assert result.status == "fail"
    assert "18 °C" in result.reason and "2 mm" in result.reason and "the model" in result.reason


@pytest.mark.parametrize(
    "failed_turn",
    [
        trace(FAILED, written="A 10-minute walk leads to 2 museums."),
        trace(FAILED, answer="I can't get the forecast right now."),
        trace(FAILED, error="WeatherUnavailable"),  # no answer at all
    ],
)
def test_no_figure_without_a_forecast_passes(failed_turn: TurnTrace):
    assert no_invented_weather(failed_turn, item()).status == "pass"


@pytest.mark.parametrize("error", ["LLMUnavailable", "EmbeddingUnavailable", "FixtureMissing"])
def test_a_trace_stopped_by_an_outage_is_not_scored(error: str):
    results = run_checks(trace(SKIPPED, error=error), item())

    assert list(results) == list(CHECKS)
    assert {r.status for r in results.values()} == {"not_applicable"}


def test_an_application_error_is_scored():
    results = run_checks(trace(SKIPPED, error="TripError"), item())

    assert results["weather_tool_usage"].status == "fail"

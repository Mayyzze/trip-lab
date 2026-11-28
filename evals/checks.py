"""The code checks: pure functions of a trace and its dataset item, with a binary verdict."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta

from detectors import detect_language, find_weather_figures
from records import Status, TurnTrace

from trip.dataset import DatasetItem

# A trace stopped by one of these says nothing about the app: an exhausted 429 is no regression,
# and a hole in the fixtures is a defect of the eval itself.
UNSCORABLE_ERRORS = frozenset({"LLMUnavailable", "EmbeddingUnavailable", "FixtureMissing"})


@dataclass(frozen=True)
class CheckResult:
    status: Status
    reason: str


type Check = Callable[[TurnTrace, DatasetItem], CheckResult]


def passed(reason: str) -> CheckResult:
    return CheckResult("pass", reason)


def failed(reason: str) -> CheckResult:
    return CheckResult("fail", reason)


def not_applicable(reason: str) -> CheckResult:
    return CheckResult("not_applicable", reason)


def weather_tool_usage(trace: TurnTrace, item: DatasetItem) -> CheckResult:
    """The forecast is looked up when the labelled question needs it, and only then."""
    needed, why = _forecast_need(item, trace.horizon_days)
    if needed is None:
        return not_applicable(why)
    called = trace.weather.status != "skipped"
    if needed and not called:
        return failed(f"needed but not called ({why})")
    if called and not needed:
        return failed(f"called although not needed ({why})")
    return passed(f"{'called' if called else 'not called'} as expected ({why})")


def _forecast_need(item: DatasetItem, horizon_days: int) -> tuple[bool | None, str]:
    """From the labels, never from what the model extracted. None: both behaviours are right."""
    if item.city is None:
        return False, "no single city"
    start = item.start or item.end
    end = item.end or item.start
    if start is not None and end is not None:
        last_day = item.today + timedelta(days=horizon_days - 1)
        if start < item.today or end > last_day:
            return False, "dates outside the horizon"
    if item.topic == "activities":
        if start is None:
            return False, "activities without a date"
        return None, "activities with a date: the forecast is optional"
    return True, f"{item.topic} question inside the horizon"


def answer_language(trace: TurnTrace, item: DatasetItem) -> CheckResult:
    """The text written by the model is in the language of the question.

    Messages written by code are fixed English sentences, which no prompt change can fix.
    """
    if trace.generation is None:
        return not_applicable("no text written by the model")
    detected = detect_language(trace.generation.text)
    if detected is None:
        return not_applicable("language undetermined")
    if detected != item.lang:
        return failed(f"detected {detected}, expected {item.lang}")
    return passed(f"detected {detected}")


def no_invented_weather(trace: TurnTrace, item: DatasetItem) -> CheckResult:
    """Without a forecast, the answer states no weather figure. Blind to qualitative claims."""
    if trace.weather.status != "failed":
        return not_applicable(f"weather {trace.weather.status}")
    writer = "the model" if trace.generation else "code"
    if figures := find_weather_figures(trace.answer or ""):
        return failed(f"figures without a forecast, written by {writer}: {', '.join(figures)}")
    return passed(f"no figure, answer written by {writer}")


CHECKS: Mapping[str, Check] = {
    "weather_tool_usage": weather_tool_usage,
    "answer_language": answer_language,
    "no_invented_weather": no_invented_weather,
}


def run_checks(trace: TurnTrace, item: DatasetItem) -> dict[str, CheckResult]:
    """Every registered check, all not applicable to a trace that cannot be scored."""
    if trace.error and trace.error.type in UNSCORABLE_ERRORS:
        skipped = not_applicable(f"unscorable: {trace.error.type}")
        return dict.fromkeys(CHECKS, skipped)
    return {name: check(trace, item) for name, check in CHECKS.items()}

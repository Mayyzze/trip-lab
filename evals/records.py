"""What the eval writes to disk: run traces, human annotations and judge labels."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict

from trip.models import (
    Completion,
    DailyForecast,
    Location,
    ParsedQuestion,
    TurnResult,
    WeatherOutcome,
)

Status = Literal["pass", "fail", "not_applicable"]


class TurnError(BaseModel):
    type: str  # class name of the exception
    message: str


class JudgeCase(BaseModel):
    """Everything the judge sees: the question, the forecast it is held to and the answer."""

    model_config = ConfigDict(frozen=True)

    question: str
    location: Location
    forecasts: tuple[DailyForecast, ...]
    answer: str


class TurnTrace(BaseModel):
    """One dataset item run through the service. Checks, judge and review read only this."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["trace"] = "trace"
    id: str  # dataset item ID
    question: str
    today: date
    horizon_days: int
    parsed: ParsedQuestion | None = None
    weather: WeatherOutcome = WeatherOutcome("skipped")
    chunk_ids: tuple[str, ...] = ()
    answer: str | None = None
    extraction: Completion | None = None
    generation: Completion | None = None  # None when code wrote the answer, or there is none
    error: TurnError | None = None

    @classmethod
    def from_turn(cls, item_id: str, turn: TurnResult, *, horizon_days: int) -> Self:
        error = turn.error
        return cls(
            id=item_id,
            question=turn.question,
            today=turn.today,
            horizon_days=horizon_days,
            parsed=turn.parsed,
            weather=turn.weather,
            chunk_ids=turn.chunk_ids,
            answer=turn.answer,
            extraction=turn.extraction,
            generation=turn.generation,
            error=TurnError(type=type(error).__name__, message=str(error)) if error else None,
        )

    def judge_case(self) -> JudgeCase | None:
        """None when there is no forecast or no answer to compare with it."""
        location = self.weather.location
        if self.weather.status != "ok" or location is None or self.answer is None:
            return None
        return JudgeCase(
            question=self.question,
            location=location,
            forecasts=self.weather.forecasts,
            answer=self.answer,
        )


class RunHeader(BaseModel):
    """First line of a trace file: what produced the traces."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["header"] = "header"
    created_at: datetime
    git_sha: str
    git_dirty: bool  # uncommitted changes in the code or data: the SHA alone would mislead
    generator_model: str
    judge_model: str
    extraction_model: str
    extraction_variant: str
    prompts_hash: str
    dataset_hash: str
    fixtures_hash: str
    expected_traces: int  # fewer lines than this means the run was interrupted


@dataclass(frozen=True)
class Run:
    path: Path
    header: RunHeader
    traces: list[TurnTrace]


class Annotation(BaseModel):
    """A human reading of one trace, free text first: the failure categories come from these."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run: str  # trace file name
    id: str  # dataset item ID
    passed: bool
    note: str


class Label(BaseModel):
    """A human verdict on a frozen judge case: it stays valid when the app is run again."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case: JudgeCase
    consistent: bool
    note: str
    origin: Literal["natural", "perturbed"]  # perturbed: the forecast values were swapped
    source: str  # "<trace file>:<item ID>", for looking the case up


def load_run(path: Path) -> Run:
    lines = _lines(path)
    if not lines:
        raise ValueError(f"empty trace file: {path}")
    header = RunHeader.model_validate_json(lines[0])
    return Run(path, header, [TurnTrace.model_validate_json(line) for line in lines[1:]])


def latest_trace_file(directory: Path) -> Path:
    """The newest trace file: their names start with the timestamp."""
    files = sorted(directory.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no trace file in {directory}, generate one first")
    return files[-1]


def read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    """[] if the file does not exist yet."""
    return [model.model_validate_json(line) for line in _lines(path)] if path.exists() else []


def append_jsonl(path: Path, records: Iterable[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as sink:
        for record in records:
            sink.write(record.model_dump_json() + "\n")


def _lines(path: Path) -> list[str]:
    # Split on "\n" only: splitlines() also splits on U+2028, which JSON leaves unescaped.
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]

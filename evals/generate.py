"""Run the app on the dataset and write one trace per item. Scores nothing."""

import asyncio
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from fixture_weather import FaultInjectingWeather, FixtureMissing
from records import RunHeader, TurnError, TurnTrace, append_jsonl

from trip.dataset import DatasetItem
from trip.extract import Extractor
from trip.ports import GuideSearch, LLMClient, WeatherProvider
from trip.services import TripService

logger = logging.getLogger(__name__)


def build_service(
    item: DatasetItem,
    *,
    weather: WeatherProvider,
    llm: LLMClient,
    extractor: Extractor,
    guides: GuideSearch,
    horizon_days: int,
    top_k: int,
) -> TripService:
    """The production service as `item` meets it: on its date, with its injected failure."""
    if "weather_down" in item.tags:
        weather = FaultInjectingWeather(weather)
    return TripService(
        weather,
        llm,
        extractor=extractor,
        guides=guides,
        today=lambda: item.today,
        horizon_days=horizon_days,
        top_k=top_k,
    )


async def generate_traces(
    items: Sequence[DatasetItem],
    service_for: Callable[[DatasetItem], TripService],
    *,
    header: RunHeader,
    horizon_days: int,
    concurrency: int,
    out: Path,
) -> list[TurnTrace]:
    """Write the header, then each trace as soon as it exists. `out` must not exist.

    `concurrency` bounds the questions in flight, not the requests: one question can make two at
    once. An expected failure becomes part of its trace; any other error stops the run.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be >= 1, got {concurrency}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.open("x", encoding="utf-8").close()  # refuses to mix two runs in one file
    append_jsonl(out, [header])
    semaphore = asyncio.Semaphore(concurrency)

    async def one(item: DatasetItem) -> TurnTrace:
        async with semaphore:
            trace = await _trace(item, service_for(item), horizon_days)
        append_jsonl(out, [trace])  # a crash must not lose the replies already paid for
        return trace

    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(one(item)) for item in items]
    return [task.result() for task in tasks]


async def _trace(item: DatasetItem, service: TripService, horizon_days: int) -> TurnTrace:
    missing: list[str] = []
    try:
        turn = await service.run(item.q)
    except* FixtureMissing as group:  # raised inside the service's TaskGroup
        missing = [str(exc) for exc in group.exceptions]
    if missing:
        logger.error("%s: %s", item.id, "; ".join(missing))
        return TurnTrace(
            id=item.id,
            question=item.q,
            today=item.today,
            horizon_days=horizon_days,
            error=TurnError(type=FixtureMissing.__name__, message="; ".join(missing)),
        )
    return TurnTrace.from_turn(item.id, turn, horizon_days=horizon_days)

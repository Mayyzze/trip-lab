"""Build evals/fixtures/weather.json: real geocoding once (free), synthetic daily forecasts.

Usage: uv run python evals/build_fixtures.py
Covers every city with a guide and every city of the dataset, so that a new question about one
of them needs no rebuild, as long as its `today` stays between FIRST_TODAY and LAST_TODAY.
"""

import asyncio
import logging
import random
import sys
from datetime import date, timedelta

import httpx
from fixture_weather import Fixtures

from trip.config import PROJECT_ROOT, get_settings
from trip.dataset import load_dataset
from trip.evaluation import normalise
from trip.models import DailyForecast, TripError
from trip.rag import read_guides
from trip.weather import OpenMeteoProvider

DATASET = PROJECT_ROOT / "evals" / "dataset.jsonl"
FIXTURES = PROJECT_ROOT / "evals" / "fixtures" / "weather.json"
SEED = 6
FIRST_TODAY = date(2026, 11, 30)
LAST_TODAY = date(2026, 12, 31)
RAIN_PROBABILITY = 0.4  # high enough that many questions meet rain, which the advice must handle

logger = logging.getLogger("build_fixtures")


def synthetic_day(seed: int, city: str, day: date) -> DailyForecast:
    """A plausible European winter day, the same for the same arguments on every machine."""
    rng = random.Random(f"{seed}|{city}|{day.isoformat()}")  # a str seed ignores PYTHONHASHSEED
    t_min = round(rng.uniform(-4, 11), 1)
    t_max = round(t_min + rng.uniform(2, 9), 1)
    if rng.random() < RAIN_PROBABILITY:
        precip = round(rng.uniform(0.5, 18), 1)
        light, moderate, heavy = (71, 73, 75) if t_max <= 1 else (61, 63, 65)
        code = light if precip < 4 else moderate if precip < 10 else heavy
    else:
        precip = 0.0
        code = rng.choice((0, 1, 2, 3))
    return DailyForecast(day=day, t_min=t_min, t_max=t_max, precip_mm=precip, weather_code=code)


async def build(cities: list[str], *, horizon_days: int, timeout_s: float) -> Fixtures:
    async with httpx.AsyncClient(timeout=timeout_s) as http:
        provider = OpenMeteoProvider(http)
        # One at a time: a few dozen calls to a free service.
        locations = {normalise(city): await provider.geocode(city) for city in cities}

    n_days = (LAST_TODAY - FIRST_TODAY).days + horizon_days
    days = [FIRST_TODAY + timedelta(days=n) for n in range(n_days)]
    # Every candidate gets forecasts, so that picking the wrong namesake is no missing fixture.
    names = sorted({normalise(loc.name) for found in locations.values() for loc in found})
    forecasts = {name: [synthetic_day(SEED, name, day) for day in days] for name in names}
    return Fixtures(seed=SEED, locations=locations, forecasts=forecasts)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    guided = {slug.replace("-", " ").title() for slug in read_guides(settings.guides_dir)}
    asked = {item.city for item in load_dataset(DATASET) if item.city}
    cities = sorted({normalise(city): city for city in guided | asked}.values())
    try:
        fixtures = asyncio.run(
            build(
                cities,
                horizon_days=settings.forecast_horizon_days,
                timeout_s=settings.http_timeout_s,
            )
        )
    except TripError as exc:
        logger.error("fixtures not written: %s", exc)
        return 1
    if unknown := [city for city, found in fixtures.locations.items() if not found]:
        logger.warning("no location found for: %s", ", ".join(unknown))
    FIXTURES.parent.mkdir(parents=True, exist_ok=True)
    FIXTURES.write_text(
        fixtures.model_dump_json(indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info(
        "%d cities, %d forecast series -> %s", len(cities), len(fixtures.forecasts), FIXTURES
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

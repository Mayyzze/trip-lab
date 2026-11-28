"""The eval weather: fixtures, injected failures and the coverage of the committed file."""

from datetime import timedelta

import pytest
from build_fixtures import FIRST_TODAY, FIXTURES, LAST_TODAY, SEED, synthetic_day
from fixture_weather import (
    FaultInjectingWeather,
    FixtureMissing,
    Fixtures,
    FixtureWeather,
)

from trip.config import PROJECT_ROOT, Settings
from trip.dataset import load_dataset
from trip.evaluation import normalise
from trip.models import TripError, WeatherUnavailable, pick_location
from trip.rag import read_guides

from .helpers import LISBON, daily_forecasts, day

KRAKOW = LISBON.model_copy(update={"name": "Kraków"})
SMALL = Fixtures(
    seed=0,
    locations={"lisbon": [LISBON], "krakow": [KRAKOW], "atlantis": []},
    forecasts={"lisbon": daily_forecasts(day(0), day(3))},
)
COMMITTED = Fixtures.model_validate_json(FIXTURES.read_text(encoding="utf-8"))
ITEMS = load_dataset(PROJECT_ROOT / "evals" / "dataset.jsonl")
HORIZON_DAYS: int = Settings.model_fields["forecast_horizon_days"].default


async def test_geocoding_ignores_case_and_accents():
    weather = FixtureWeather(SMALL)

    assert await weather.geocode(" Kraków ") == [KRAKOW]
    assert await weather.geocode("Atlantis") == []


async def test_a_forecast_covers_the_requested_days():
    forecasts = await FixtureWeather(SMALL).get_forecast(LISBON, day(1), day(2))

    assert [f.day for f in forecasts] == [day(1), day(2)]


async def test_an_unknown_city_is_a_missing_fixture():
    with pytest.raises(FixtureMissing, match="Madrid"):
        await FixtureWeather(SMALL).geocode("Madrid")


@pytest.mark.parametrize("location", [LISBON, KRAKOW])  # one day short, no series at all
async def test_a_day_without_data_is_a_missing_fixture(location):
    with pytest.raises(FixtureMissing):
        await FixtureWeather(SMALL).get_forecast(location, day(3), day(4))


def test_a_missing_fixture_is_not_an_application_error():
    assert not issubclass(FixtureMissing, TripError)


async def test_the_injected_failure_hits_the_forecast_only():
    weather = FaultInjectingWeather(FixtureWeather(SMALL))

    assert await weather.geocode("Lisbon") == [LISBON]
    with pytest.raises(WeatherUnavailable, match="injected"):
        await weather.get_forecast(LISBON, day(1), day(1))


def test_a_synthetic_day_depends_only_on_its_seed_city_and_date():
    assert synthetic_day(6, "lisbon", day(1)) == synthetic_day(6, "lisbon", day(1))
    assert synthetic_day(6, "lisbon", day(1)) != synthetic_day(6, "porto", day(1))
    assert synthetic_day(6, "lisbon", day(1)) != synthetic_day(7, "lisbon", day(1))


def test_the_committed_forecasts_come_from_the_generator():
    # Fails after a change to the generator without a rebuild.
    assert COMMITTED.seed == SEED
    for city, series in COMMITTED.forecasts.items():
        assert series == [synthetic_day(SEED, city, f.day) for f in series]


def test_every_guide_city_and_dataset_city_has_the_whole_period():
    asked = {item.city for item in ITEMS if item.city}
    guided = set(read_guides(PROJECT_ROOT / "data" / "guides"))
    last_day = LAST_TODAY + timedelta(days=HORIZON_DAYS - 1)

    for city in asked | guided:
        candidates = COMMITTED.locations[normalise(city)]
        assert candidates, city
        for location in candidates:
            days = [f.day for f in COMMITTED.forecasts[normalise(location.name)]]
            assert (days[0], days[-1]) == (FIRST_TODAY, last_day)
            assert len(days) == (last_day - FIRST_TODAY).days + 1


def test_every_dataset_date_is_inside_the_fixture_period():
    assert all(FIRST_TODAY <= item.today <= LAST_TODAY for item in ITEMS)


async def test_the_dataset_meets_both_rain_and_dry_weather():
    weather = FixtureWeather(COMMITTED)
    rainy: list[bool] = []
    for item in ITEMS:
        start, end = item.start, item.end
        if item.city is None or item.topic == "activities" or "weather_down" in item.tags:
            continue
        start = start or item.today
        end = end or item.today + timedelta(days=2)
        if end > item.today + timedelta(days=HORIZON_DAYS - 1):
            continue
        location = pick_location(
            item.city, await weather.geocode(item.city),
            country=item.country, region=item.region,
        )
        forecasts = await weather.get_forecast(location, start, end)
        rainy.append(any(f.precip_mm > 0 for f in forecasts))

    assert sum(rainy) >= 5
    assert rainy.count(False) >= 5

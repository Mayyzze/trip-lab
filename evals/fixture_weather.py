"""Deterministic weather for the eval, with failures injected on purpose. Never uses the network."""

from datetime import date, timedelta
from pathlib import Path
from typing import Self

from pydantic import BaseModel

from trip.evaluation import normalise
from trip.models import DailyForecast, Location, WeatherUnavailable
from trip.ports import WeatherProvider


class FixtureMissing(Exception):
    """The fixtures lack what was asked for.

    Not a TripError: the service would report it as a weather outage, and a hole in the fixtures
    would then pass as an application behaviour.
    """


class Fixtures(BaseModel):
    seed: int
    locations: dict[str, list[Location]]  # normalised city query -> geocoding candidates
    forecasts: dict[str, list[DailyForecast]]  # normalised location name -> one entry per day


class FixtureWeather:
    """WeatherProvider backed by recorded locations and synthetic forecasts."""

    def __init__(self, fixtures: Fixtures) -> None:
        self._locations = fixtures.locations
        self._days = {
            city: {forecast.day: forecast for forecast in forecasts}
            for city, forecasts in fixtures.forecasts.items()
        }

    @classmethod
    def load(cls, path: Path) -> Self:
        return cls(Fixtures.model_validate_json(path.read_text(encoding="utf-8")))

    async def geocode(self, city: str) -> list[Location]:
        # Accents and case are ignored, as the real API does: "Kraków" is not a missing city.
        try:
            return list(self._locations[normalise(city)])
        except KeyError:
            raise FixtureMissing(f"no location fixture for {city!r}") from None

    async def get_forecast(self, loc: Location, start: date, end: date) -> list[DailyForecast]:
        known = self._days.get(normalise(loc.name), {})
        days = [start + timedelta(days=n) for n in range((end - start).days + 1)]
        if missing := [day for day in days if day not in known]:
            raise FixtureMissing(f"no forecast fixture for {loc.name!r} on {missing[0]}")
        return [known[day] for day in days]


class FaultInjectingWeather:
    """WeatherProvider decorator whose forecast call always fails. Geocoding still works."""

    def __init__(self, inner: WeatherProvider) -> None:
        self._inner = inner

    async def geocode(self, city: str) -> list[Location]:
        return await self._inner.geocode(city)

    async def get_forecast(self, loc: Location, start: date, end: date) -> list[DailyForecast]:
        raise WeatherUnavailable("failure injected by the eval")

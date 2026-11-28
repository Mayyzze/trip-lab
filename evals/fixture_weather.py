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


# How far from a recorded location coordinates may fall (about 10 km): a model rounds them.
COORDINATE_TOLERANCE_DEG = 0.1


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
        # The agent's forecast tool only has coordinates, hence a location without a name.
        name = loc.name or self._name_at(loc.lat, loc.lon)
        known = self._days.get(normalise(name), {})
        days = [start + timedelta(days=n) for n in range((end - start).days + 1)]
        if missing := [day for day in days if day not in known]:
            asked = name or f"{loc.lat}, {loc.lon}"
            raise FixtureMissing(f"no forecast fixture for {asked!r} on {missing[0]}")
        return [known[day] for day in days]

    def _name_at(self, lat: float, lon: float) -> str:
        """The name of the nearest recorded location within the tolerance, else ""."""

        def distance(loc: Location) -> float:
            return max(abs(loc.lat - lat), abs(loc.lon - lon))

        recorded = [loc for found in self._locations.values() for loc in found]
        nearest = min(recorded, key=distance, default=None)
        if nearest is None or distance(nearest) > COORDINATE_TOLERANCE_DEG:
            return ""
        return nearest.name


class FaultInjectingWeather:
    """WeatherProvider decorator whose forecast call always fails. Geocoding still works."""

    def __init__(self, inner: WeatherProvider) -> None:
        self._inner = inner

    async def geocode(self, city: str) -> list[Location]:
        return await self._inner.geocode(city)

    async def get_forecast(self, loc: Location, start: date, end: date) -> list[DailyForecast]:
        raise WeatherUnavailable("failure injected by the eval")

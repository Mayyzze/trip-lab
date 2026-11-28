"""The agent's tools: Pydantic arguments, and thin wrappers around the existing ports."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from trip.models import (
    DailyForecast,
    GuidesNotFound,
    Location,
    ToolSpec,
    WeatherUnavailable,
    check_forecast_window,
    pick_location,
)
from trip.ports import GuideSearch, WeatherProvider
from trip.rag import slugify

MAX_CANDIDATES = 3
MAX_FORECAST_SPAN_DAYS = 7  # keeps a result well under the size cap of a tool message
MAX_HIT_CHARS = 600


@dataclass(frozen=True)
class Tool[A: BaseModel, R: BaseModel]:
    name: str
    description: str  # this is the prompt the model uses to choose the tool
    args_model: type[A]
    run: Callable[[A], Awaitable[R]]  # raises a TripError for anything the model can act on
    timeout_s: float = 10.0

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.args_model.model_json_schema())


class ToolArgs(BaseModel):
    """Base of every argument model. Fields stay flat, so that the schema has no $ref."""

    # A misspelled argument must come back as an error, not be silently dropped.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


CityName = Annotated[str, StringConstraints(min_length=1, max_length=80)]


class GeocodeArgs(ToolArgs):
    city: CityName = Field(description='City name only, without region or country, e.g. "Porto".')
    country_code: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z]{2}$",
        description='ISO 3166-1 alpha-2 country code, e.g. "PT". Only if the user names a country.',
    )


class ForecastArgs(ToolArgs):
    lat: float = Field(ge=-90, le=90, description="Latitude in decimal degrees, from geocode.")
    lon: float = Field(ge=-180, le=180, description="Longitude in decimal degrees, from geocode.")
    start: date = Field(description="First day, YYYY-MM-DD.")
    end: date = Field(
        description=(
            f"Last day, YYYY-MM-DD, included. At most {MAX_FORECAST_SPAN_DAYS} days in total."
        )
    )

    @model_validator(mode="after")
    def check_span(self) -> Self:
        # ValueError, not a TripError: Pydantic turns only the former into a ValidationError.
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) is before start ({self.start})")
        days = (self.end - self.start).days + 1
        if days > MAX_FORECAST_SPAN_DAYS:
            raise ValueError(f"{days} days requested, at most {MAX_FORECAST_SPAN_DAYS} per call")
        return self


class SearchGuideArgs(ToolArgs):
    query: str = Field(
        min_length=1,
        max_length=200,
        description='What to look for, e.g. "indoor activities for a rainy day".',
    )
    city: CityName = Field(description='City whose travel guide is searched, e.g. "Porto".')
    k: int = Field(ge=1, le=6, description="Number of extracts to return.")


class GeocodeResult(BaseModel):
    candidates: list[Location]


class ForecastResult(BaseModel):
    days: list[DailyForecast]


class GuideHit(BaseModel):
    chunk_id: str
    section: str
    text: str


class SearchGuideResult(BaseModel):
    hits: list[GuideHit]


def geocode_tool(weather: WeatherProvider) -> Tool[GeocodeArgs, GeocodeResult]:
    async def run(args: GeocodeArgs) -> GeocodeResult:
        country = args.country_code.upper() if args.country_code else None
        found = await weather.geocode(args.city)
        # Raises CityNotFound or AmbiguousCity: the model must not pick a namesake on its own.
        best = pick_location(args.city, found, country=country)
        others = [c for c in found if c != best and (not country or c.country_code == country)]
        return GeocodeResult(candidates=[best, *others][:MAX_CANDIDATES])

    return Tool(
        name="geocode",
        description=(
            "Find the coordinates of a city. Call it before get_forecast. Returns up to "
            f"{MAX_CANDIDATES} candidates, the most likely first. Fails if the city is unknown "
            "or if several cities of that name are equally plausible."
        ),
        args_model=GeocodeArgs,
        run=run,
    )


def forecast_tool(
    weather: WeatherProvider, *, today: date, horizon_days: int
) -> Tool[ForecastArgs, ForecastResult]:
    async def run(args: ForecastArgs) -> ForecastResult:
        check_forecast_window(args.start, args.end, today=today, horizon_days=horizon_days)
        # The port takes a Location, of which only the coordinates are known here.
        location = Location(name="", country="", lat=args.lat, lon=args.lon)
        days = await weather.get_forecast(location, args.start, args.end)
        if not days:
            raise WeatherUnavailable("no forecast available for these dates")
        return ForecastResult(days=days)

    return Tool(
        name="get_forecast",
        description=(
            "Get the daily weather forecast at given coordinates. This is the only source of "
            f"weather facts. Covers today and the next {horizon_days - 1} days. Returns for "
            "each day: t_min and t_max in °C, precip_mm, and weather_code, a WMO code (0-1 "
            "clear, 2 partly cloudy, 3 overcast, 45-48 fog, 51-57 drizzle, 61-67 rain, 71-77 "
            "snow, 80-82 rain showers, 85-86 snow showers, 95-99 thunderstorm)."
        ),
        args_model=ForecastArgs,
        run=run,
    )


def search_guide_tool(guides: GuideSearch) -> Tool[SearchGuideArgs, SearchGuideResult]:
    async def run(args: SearchGuideArgs) -> SearchGuideResult:
        hits = await guides.search(args.query, k=args.k, city=slugify(args.city))
        if not hits:
            raise GuidesNotFound(f"no travel guide is available for {args.city!r}")
        return SearchGuideResult(
            hits=[
                GuideHit(
                    chunk_id=hit.chunk.id,
                    section=hit.chunk.section,
                    text=hit.chunk.text[:MAX_HIT_CHARS],
                )
                for hit in hits
            ]
        )

    return Tool(
        name="search_guide",
        description=(
            "Search the travel guide of one city for things to see, do, eat or visit. Returns "
            "extracts of the guide. It knows nothing about the weather."
        ),
        args_model=SearchGuideArgs,
        run=run,
    )


def build_tools(
    weather: WeatherProvider, guides: GuideSearch, *, today: date, horizon_days: int
) -> dict[str, Tool[Any, Any]]:
    tools: list[Tool[Any, Any]] = [
        geocode_tool(weather),
        forecast_tool(weather, today=today, horizon_days=horizon_days),
        search_guide_tool(guides),
    ]
    return {tool.name: tool for tool in tools}

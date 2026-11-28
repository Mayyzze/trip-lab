import argparse
import asyncio
import importlib
import logging
import sys
from datetime import date

import httpx
from mistralai.client import Mistral

from trip.agent import AgentResult, run_agent
from trip.cache import CachedWeather
from trip.config import PROJECT_ROOT, Settings, get_settings
from trip.extract import VARIANTS
from trip.faults import CORRUPTIONS, OUTAGES, CorruptingLLM, failing
from trip.llm import MistralEmbedder, MistralLLM
from trip.models import AmbiguousCity, TripError
from trip.ports import LLMClient, WeatherProvider
from trip.rag import Retriever, load_or_build
from trip.services import TripService
from trip.tools import build_tools
from trip.tracing import ConsoleTracer, JsonlTracer, MultiTracer, Tracer
from trip.weather import OpenMeteoProvider

AGENT_TRACES = PROJECT_ROOT / "traces" / "agent.jsonl"

logger = logging.getLogger(__name__)

def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    # Dispatched by hand: argparse subcommands would break `trip "<question>"`.
    if argv[:1] == ["agent"]:
        return _agent_main(argv[1:])

    parser = argparse.ArgumentParser(prog="trip")
    parser.add_argument("question")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logs")
    args = parser.parse_args(argv)

    _configure_logging(logging.DEBUG if args.verbose else logging.WARNING)

    settings = get_settings()
    client = Mistral(api_key=settings.mistral_api_key.get_secret_value())
    mistral = MistralLLM(client=client, settings=settings)
    embedder = MistralEmbedder(
        client=client, model=settings.embed_model, batch_size=settings.embed_batch_size
    )

    async def core(question: str) -> None:
        index = await load_or_build(settings.guides_dir, settings.index_dir, embedder, settings)
        async with httpx.AsyncClient(timeout=5.0) as http:
            service = TripService(
                _live_weather(http, settings),
                llm=mistral,
                extractor=VARIANTS[settings.extraction_variant](mistral),
                guides=Retriever(index, embedder),
                horizon_days=settings.forecast_horizon_days,
                top_k=settings.rag_top_k,
            )
            print(await service.answer(question))


    try:
        asyncio.run(core(args.question))
    except AmbiguousCity as exc:
        options = "\n".join(f"  - {c.label()}" for c in exc.candidates)
        print(f"Which {exc.city}?\n{options}\nAdd the region or country to your question.", file=sys.stderr)
        return 1
    except TripError as exc:
        logger.debug("request failed", exc_info=True)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _agent_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="trip agent")
    parser.add_argument("goal")
    parser.add_argument("--max-steps", type=_positive_int, default=8)
    parser.add_argument("--budget", type=_positive_int, default=20_000, help="token budget")
    parser.add_argument("--fail", choices=sorted(OUTAGES), help="this tool always fails")
    parser.add_argument(
        "--corrupt-args",
        choices=sorted(CORRUPTIONS),
        help="damage the arguments of the first call to this tool",
    )
    parser.add_argument(
        "--fixture-weather",
        action="store_true",
        help="synthetic weather, on a fixed date (see evals/build_fixtures.py)",
    )
    parser.add_argument("--verbose", action="store_true", help="print each step")
    args = parser.parse_args(argv)

    _configure_logging(logging.WARNING)

    settings = get_settings()
    client = Mistral(api_key=settings.mistral_api_key.get_secret_value())
    llm: LLMClient = MistralLLM(client=client, settings=settings)
    if args.corrupt_args:
        llm = CorruptingLLM(llm, args.corrupt_args)
    embedder = MistralEmbedder(
        client=client, model=settings.embed_model, batch_size=settings.embed_batch_size
    )
    tracer: Tracer = JsonlTracer(AGENT_TRACES)
    if args.verbose:
        tracer = MultiTracer(tracer, ConsoleTracer(sys.stderr))

    async def core() -> AgentResult:
        index = await load_or_build(settings.guides_dir, settings.index_dir, embedder, settings)
        async with httpx.AsyncClient(timeout=settings.http_timeout_s) as http:
            if args.fixture_weather:
                weather, today = _fixture_weather()
                print(f"fixture weather: today is {today}", file=sys.stderr)
            else:
                weather, today = _live_weather(http, settings), date.today()
            tools = build_tools(
                weather,
                Retriever(index, embedder),
                today=today,
                horizon_days=settings.forecast_horizon_days,
            )
            if args.fail:
                tools[args.fail] = failing(tools[args.fail], OUTAGES[args.fail])
            return await run_agent(
                args.goal,
                tools,
                llm=llm,
                today=today,
                max_steps=args.max_steps,
                token_budget=args.budget,
                tracer=tracer,
            )

    try:
        result = asyncio.run(core())
    except TripError as exc:
        logger.debug("agent run failed", exc_info=True)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return _report(result)


def _report(result: AgentResult) -> int:
    spent = f"{len(result.steps)} step(s), {result.tokens_used} tokens"
    if result.stop_reason != "final":
        print(f"stopped on {result.stop_reason} without an answer ({spent})", file=sys.stderr)
        return 1
    if result.answer is None:
        print(f"error: the model returned an empty answer ({spent})", file=sys.stderr)
        return 1
    print(result.answer)
    if result.steps[-1].turn.finish_reason == "length":
        print("warning: the answer was cut off by the token limit", file=sys.stderr)
    return 0


def _configure_logging(level: int) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # httpx loggue chaque requête en INFO


def _live_weather(http: httpx.AsyncClient, settings: Settings) -> WeatherProvider:
    weather: WeatherProvider = OpenMeteoProvider(http)
    if settings.weather_cache_enabled:
        weather = CachedWeather(weather, forecast_ttl_s=settings.forecast_cache_ttl_s)
    return weather


def _fixture_weather() -> tuple[WeatherProvider, date]:
    """The eval weather and the date to pretend it is: the fixtures cover a fixed period."""
    # evals/ is not part of the package: loaded from the repository, only when asked for.
    sys.path.append(str(PROJECT_ROOT / "evals"))
    fixtures = importlib.import_module("build_fixtures")
    provider = importlib.import_module("fixture_weather").FixtureWeather
    return provider.load(fixtures.FIXTURES), fixtures.FIRST_TODAY


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value

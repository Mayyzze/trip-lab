import asyncio
import hashlib
import math
import re
from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel

from trip.extract import Extraction
from trip.models import (
    AgentMessage,
    AssistantTurn,
    Completion,
    DailyForecast,
    Evidence,
    Location,
    Message,
    ParsedQuestion,
    ToolSpec,
    WeatherUnavailable,
)
from trip.rag import Chunk, Hit


def completion(text: str, finish_reason: str = "stop") -> Completion:
    return Completion(
        text=text,
        prompt_tokens=100,
        completion_tokens=20,
        finish_reason=finish_reason,
        latency_s=0.5,
        retries=0,
    )


@dataclass(frozen=True)
class CompletionRequest:
    messages: list[Message]
    max_tokens: int
    response_schema: type[BaseModel] | None


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds
        
class FakeEmbedder:
    """Hashed bag of words: texts sharing words get similar vectors, offline and deterministic."""

    DIM = 1024

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.DIM
        for token in re.findall(r"\w+", text.lower()):
            digest = hashlib.sha256(token.encode()).digest()  # hash() changes between runs
            vector[int.from_bytes(digest[:8]) % self.DIM] += 1.0
        norm = math.hypot(*vector)
        return [v / norm for v in vector] if norm else vector

class FakeLLM:
    """Stands for the model behind each port: Extractor, ChatModel and LLMClient."""

    def __init__(
        self,
        parsed: ParsedQuestion | None = None,
        answer: str = "Sunny in Lisbon.",
        *,
        reply: Completion | None = None,
    ) -> None:
        self._parsed = parsed
        self._answer = answer
        self._reply = reply
        self.written: list[tuple[str, Evidence]] = []
        self.completed: list[CompletionRequest] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int,
        response_schema: type[BaseModel] | None = None,
    ) -> Completion:
        if self._reply is None:
            raise AssertionError("FakeLLM.complete called but nothing was configured")
        self.completed.append(CompletionRequest(messages, max_tokens, response_schema))
        return self._reply

    async def extract(self, question: str, today: date) -> Extraction:
        if self._parsed is None:
            raise AssertionError("FakeLLM.extract called but nothing was configured")
        return Extraction(self._parsed, completion(self._parsed.model_dump_json()))

    async def write_answer(self, question: str, evidence: Evidence) -> Completion:
        self.written.append((question, evidence))
        return completion(self._answer)

    async def chat_with_tools(
        self, messages: list[AgentMessage], tools: list[ToolSpec], *, max_tokens: int
    ) -> AssistantTurn:
        raise AssertionError("FakeLLM does not call tools: use ScriptedLLM")


@dataclass(frozen=True)
class ToolRequest:
    messages: list[AgentMessage]
    tools: list[ToolSpec]
    max_tokens: int


class ScriptedLLM:
    """Plays the given turns in order, and records what the agent sent for each of them."""

    def __init__(self, turns: list[AssistantTurn]) -> None:
        self._turns = list(turns)
        self.requests: list[ToolRequest] = []

    async def chat_with_tools(
        self, messages: list[AgentMessage], tools: list[ToolSpec], *, max_tokens: int
    ) -> AssistantTurn:
        # Copied: the agent keeps appending to its own list after the call.
        self.requests.append(ToolRequest(list(messages), list(tools), max_tokens))
        if len(self.requests) > len(self._turns):
            raise AssertionError(
                f"the agent asked for turn {len(self.requests)}, only {len(self._turns)} scripted"
            )
        return self._turns[len(self.requests) - 1]

    async def write_answer(self, question: str, evidence: Evidence) -> Completion:
        raise AssertionError("the agent must not call write_answer")

class FakeGuides:
    """Returns the chunks of the requested city slug, or raises `error`."""

    def __init__(self, *chunks: Chunk, error: Exception | None = None) -> None:
        self._chunks = chunks
        self._error = error
        self.calls: list[tuple[str, int, str | None]] = []

    async def search(self, query: str, k: int = 4, city: str | None = None) -> list[Hit]:
        self.calls.append((query, k, city))
        await asyncio.sleep(0)
        if self._error:
            raise self._error
        return [Hit(c, 0.5) for c in self._chunks if c.city == city][:k]

class FakeWeather:
    def __init__(
        self,
        locations: dict[str, list[Location]] | None = None,
        forecasts: list[DailyForecast] | None = None,
        *,
        failing: frozenset[str] = frozenset(),
    ) -> None:
        self._locations = locations or {}
        self._forecasts = forecasts or []
        self._failing = failing
        self.calls: list[tuple[object, ...]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def geocode(self, city: str) -> list[Location]:
        self.calls.append(("geocode", city))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(0)  # yield to the loop, like a real network call
            if city in self._failing:
                raise WeatherUnavailable(f"forced failure for {city}")
            return list(self._locations.get(city, []))
        finally:
            self.in_flight -= 1

    async def get_forecast(self, loc: Location, start: date, end: date) -> list[DailyForecast]:
        self.calls.append(("get_forecast", loc, start, end))
        return [f for f in self._forecasts if start <= f.day <= end]   # bounds included, per the port
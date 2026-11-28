from datetime import date
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel

from trip.models import (
    AgentMessage,
    AssistantTurn,
    Completion,
    DailyForecast,
    Evidence,
    Location,
    Message,
    ToolSpec,
)

if TYPE_CHECKING:  # rag.py imports this module
    from trip.rag import Hit


class LLMClient(Protocol):
    async def write_answer(self, question: str, evidence: Evidence) -> Completion:
        """Write the answer to `question` using only the evidence.

        Raises LLMUnavailable if no reply can be obtained, TripError if the reply is empty.
        """
        ...

    async def chat_with_tools(
        self, messages: list[AgentMessage], tools: list[ToolSpec], *, max_tokens: int
    ) -> AssistantTurn:
        """The model's next turn: either text, or calls to some of `tools`.

        The arguments of a call are returned as the model wrote them, without any validation.
        Raises LLMUnavailable if no reply can be obtained.
        """
        ...

class ChatModel(Protocol):
    async def complete(
        self,
        messages: list[Message],
        *,
        max_tokens: int,
        response_schema: type[BaseModel] | None = None,
    ) -> Completion:
        """One deterministic reply to `messages` (temperature 0).

        With `response_schema`, the reply is constrained to that JSON schema; it is not validated
        and can be truncated, so check `finish_reason`.
        Raises LLMUnavailable if no reply can be obtained.
        """
        ...

class GuideSearch(Protocol):
    async def search(self, query: str, k: int = 4, city: str | None = None) -> list["Hit"]:
        """The guide chunks closest to `query` for a city slug, best first. [] without a guide.

        Raises EmbeddingUnavailable if the query cannot be embedded.
        """
        ...

class Embedder(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text, in the same order. Vectors need not be normalised.

        Raises EmbeddingUnavailable if the provider cannot be reached.
        """
        ...

class WeatherProvider(Protocol):
    async def geocode(self, city: str) -> list[Location]:
        """Return the locations matching `city`, best match first.

        Returns [] if nothing matches; that is not an error.
        Raises WeatherUnavailable if the provider cannot be reached.
        """
        ...

    async def get_forecast(self, loc: Location, start: date, end: date) -> list[DailyForecast]:
        """Return one DailyForecast per day from `start` to `end`, both included.

        Raises WeatherUnavailable if the provider cannot be reached.
        """
        ...
"""Failures injected on purpose, to watch the agent cope with them. For manual testing."""

import json
from dataclasses import replace
from typing import Any

from trip.models import (
    AgentMessage,
    AssistantTurn,
    Completion,
    EmbeddingUnavailable,
    Evidence,
    ToolCall,
    ToolSpec,
    TripError,
    WeatherUnavailable,
)
from trip.ports import LLMClient
from trip.tools import Tool

# The error each tool raises when the service behind it is down.
OUTAGES: dict[str, TripError] = {
    "geocode": WeatherUnavailable("weather service unavailable"),
    "get_forecast": WeatherUnavailable("weather service unavailable"),
    "search_guide": EmbeddingUnavailable("embedding service unavailable"),
}

# tool name -> (arguments to overwrite, arguments to drop)
CORRUPTIONS: dict[str, tuple[dict[str, Any], tuple[str, ...]]] = {
    "get_forecast": ({"lat": 999}, ("end",)),
}


def failing(tool: Tool[Any, Any], error: TripError) -> Tool[Any, Any]:
    """`tool` with the same schema, whose every run raises `error`."""

    async def run(args: Any) -> Any:
        raise error

    return replace(tool, run=run)


class CorruptingLLM:
    """Damages the arguments of the first call to `tool_name`, before anyone validates them.

    Done on the model's side, so that the history shows the arguments the error is about.
    """

    def __init__(self, inner: LLMClient, tool_name: str) -> None:
        self._inner = inner
        self._tool_name = tool_name
        self._done = False

    async def write_answer(self, question: str, evidence: Evidence) -> Completion:
        return await self._inner.write_answer(question, evidence)

    async def chat_with_tools(
        self, messages: list[AgentMessage], tools: list[ToolSpec], *, max_tokens: int
    ) -> AssistantTurn:
        turn = await self._inner.chat_with_tools(messages, tools, max_tokens=max_tokens)
        return replace(turn, tool_calls=[self._corrupt(call) for call in turn.tool_calls])

    def _corrupt(self, call: ToolCall) -> ToolCall:
        if self._done or call.name != self._tool_name:
            return call
        self._done = True
        overwrite, drop = CORRUPTIONS[self._tool_name]
        try:
            arguments = json.loads(call.arguments)
        except json.JSONDecodeError:
            return call  # already invalid
        if not isinstance(arguments, dict):
            return call
        damaged = {k: v for k, v in (arguments | overwrite).items() if k not in drop}
        return replace(call, arguments=json.dumps(damaged))

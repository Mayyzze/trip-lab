"""A tool-calling loop written by hand. Knows nothing about any SDK or any particular tool."""

import asyncio
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import ValidationError

from trip.models import (
    AgentMessage,
    AmbiguousCity,
    AssistantMessage,
    AssistantTurn,
    SystemMessage,
    ToolCall,
    ToolMessage,
    TripError,
    UserMessage,
)
from trip.ports import LLMClient
from trip.prompts import agent_system_prompt
from trip.tools import Tool
from trip.tracing import Tracer, TraceRecord

MAX_TURN_TOKENS = 1_500  # room for a plan of a few days
MAX_RESULT_CHARS = 4_000
TRUNCATION_MARKER = "...[truncated]"
MAX_AMBIGUOUS_CANDIDATES = 5

type StopReason = Literal["final", "max_steps", "token_budget"]


@dataclass(frozen=True)
class ToolExecution:
    """One tool call and what the model is told about it."""

    call: ToolCall
    content: str  # the tool message: a result or an error, capped
    args: dict[str, Any] | None = None  # the validated arguments, None if validation failed
    error: dict[str, Any] | None = None  # {"type": ..., "message": ...}
    truncated: bool = False


@dataclass(frozen=True)
class Step:
    """One model turn and the tool calls it asked for."""

    index: int  # from 1
    turn: AssistantTurn
    executions: tuple[ToolExecution, ...] = ()


@dataclass(frozen=True)
class AgentResult:
    answer: str | None  # None unless the model gave a final answer
    stop_reason: StopReason
    steps: list[Step]
    tokens_used: int


async def run_agent(
    goal: str,
    tools: Mapping[str, Tool[Any, Any]],
    *,
    llm: LLMClient,
    today: date,
    max_steps: int = 8,
    token_budget: int = 20_000,
    tracer: Tracer | None = None,
) -> AgentResult:
    """Let the model call `tools` until it answers, or until a limit is reached.

    The budget is checked before each model call, so it can be exceeded by one call at most.
    Raises LLMUnavailable if the model cannot be reached. A bug in a tool propagates.
    """
    run_id = uuid.uuid4().hex[:8]
    specs = [tool.spec() for tool in tools.values()]
    messages: list[AgentMessage] = [SystemMessage(agent_system_prompt(today)), UserMessage(goal)]
    steps: list[Step] = []
    tokens_used = 0

    def trace(step: int, kind: Literal["llm", "tool", "stop"], status: str, **fields: Any) -> None:
        if tracer:
            tracer.record(TraceRecord(run_id, step, kind, status, tokens_used, **fields))

    def stop(reason: StopReason, answer: str | None = None) -> AgentResult:
        trace(len(steps), "stop", reason)
        return AgentResult(answer, reason, steps, tokens_used)

    for index in range(1, max_steps + 1):
        if tokens_used >= token_budget:
            return stop("token_budget")
        turn = await llm.chat_with_tools(
            messages, specs, max_tokens=min(MAX_TURN_TOKENS, token_budget - tokens_used)
        )
        tokens_used += turn.usage.total
        trace(index, "llm", turn.finish_reason, tokens=turn.usage.total)
        # Before the tool messages: each of them answers a call announced by this message.
        messages.append(AssistantMessage(turn.content, tuple(turn.tool_calls)))
        if not turn.tool_calls:
            steps.append(Step(index, turn))
            return stop("final", turn.content)

        executions: list[ToolExecution] = []
        # One at a time, in order. Every call gets an answer, even after a failed one.
        for call in turn.tool_calls:
            done = await execute(call, tools)
            executions.append(done)
            messages.append(ToolMessage(call.id, call.name, done.content))
            trace(
                index,
                "tool",
                "error" if done.error else "ok",
                tool=call.name,
                raw_args=call.arguments,
                args=done.args,
                error=done.error,
                result_chars=len(done.content),
                truncated=done.truncated,
            )
        steps.append(Step(index, turn, tuple(executions)))
    return stop("max_steps")


async def execute(call: ToolCall, tools: Mapping[str, Tool[Any, Any]]) -> ToolExecution:
    """Validate and run one call. Expected errors become its content, for the model to act on.

    Anything else is a bug and propagates: reported as a tool failure, it would go unnoticed.
    """
    tool = tools.get(call.name)
    if tool is None:
        available = ", ".join(tools)
        return _failed(call, "UnknownTool", f"no tool {call.name!r}. Available: {available}")

    # Its own `try`: a ValidationError raised inside `run` would be a bug, not bad arguments.
    try:
        args = tool.args_model.model_validate_json(call.arguments)
    except ValidationError as exc:
        problems = [
            {"loc": ".".join(map(str, e["loc"])), "msg": e["msg"]}
            for e in exc.errors(include_url=False)
        ]
        return _failed(call, "ValidationError", problems)
    validated = args.model_dump(mode="json")

    try:
        async with asyncio.timeout(tool.timeout_s) as deadline:
            result = await tool.run(args)
    except TripError as exc:
        return _failed(call, type(exc).__name__, _describe(exc), validated)
    except TimeoutError:
        if not deadline.expired():  # raised by the tool itself, not by our deadline
            raise
        message = f"no result after {tool.timeout_s} s"
        return _failed(call, "ToolTimeout", message, validated)

    content, truncated = _cap(result.model_dump_json())
    return ToolExecution(call, content, args=validated, truncated=truncated)


def _failed(
    call: ToolCall, kind: str, message: object, args: dict[str, Any] | None = None
) -> ToolExecution:
    error = {"type": kind, "message": message}
    content, truncated = _cap(json.dumps({"error": error}, ensure_ascii=False))
    return ToolExecution(call, content, args=args, error=error, truncated=truncated)


def _describe(exc: TripError) -> str:
    if not isinstance(exc, AmbiguousCity):
        return str(exc)
    # geocode takes no region: the coordinates let the model go on once the user has chosen.
    options = "; ".join(
        f"{c.label()} lat={c.lat} lon={c.lon}" for c in exc.candidates[:MAX_AMBIGUOUS_CANDIDATES]
    )
    return (
        f"{exc}. Candidates: {options}. Ask the user which one they mean, unless their request "
        "already says so."
    )


def _cap(content: str) -> tuple[str, bool]:
    """At most MAX_RESULT_CHARS characters, marker included, so no result floods the context."""
    if len(content) <= MAX_RESULT_CHARS:
        return content, False
    return content[: MAX_RESULT_CHARS - len(TRUNCATION_MARKER)] + TRUNCATION_MARKER, True

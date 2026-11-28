"""What an agent run did, event by event."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, TextIO


@dataclass(frozen=True)
class TraceRecord:
    """One event of a run: a model call, a tool call, or the end of the loop."""

    run_id: str
    step: int
    kind: Literal["llm", "tool", "stop"]
    status: str  # llm: the finish reason; tool: "ok" or "error"; stop: the stop reason
    tokens_used: int  # since the start of the run
    tokens: int | None = None  # llm only: the cost of this call
    tool: str | None = None
    raw_args: str | None = None  # as received from the model
    args: dict[str, Any] | None = None  # after validation, None if it failed
    error: dict[str, Any] | None = None
    result_chars: int | None = None  # size of the tool message sent to the model
    truncated: bool = False


class Tracer(Protocol):
    def record(self, record: TraceRecord) -> None: ...


class JsonlTracer:
    """Appends one JSON line per record."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def record(self, record: TraceRecord) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Reopened each time: what happened before a crash is on disk.
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


class ConsoleTracer:
    """Prints each record as it happens."""

    def __init__(self, out: TextIO) -> None:
        self._out = out

    def record(self, record: TraceRecord) -> None:
        head = f"[{record.run_id} step {record.step}]"
        total = f"total tokens {record.tokens_used}"
        match record.kind:
            case "llm":
                line = f"{head} llm: {record.status}, {record.tokens} tokens, {total}"
            case "tool":
                line = (
                    f"{head} {record.tool}({record.raw_args}) -> {record.status}, "
                    f"{record.result_chars} chars, {total}"
                )
                if record.truncated:
                    line += " (truncated)"
                if record.error:
                    line += f"\n    {json.dumps(record.error, ensure_ascii=False)}"
            case "stop":
                line = f"{head} stop: {record.status}, {total}"
        print(line, file=self._out, flush=True)


class MultiTracer:
    def __init__(self, *tracers: Tracer) -> None:
        self._tracers = tracers

    def record(self, record: TraceRecord) -> None:
        for tracer in self._tracers:
            tracer.record(record)

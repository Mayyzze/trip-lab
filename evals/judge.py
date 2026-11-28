"""The LLM judge: is the advice consistent with the forecast? Verdicts are cached on disk."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError
from records import JudgeCase, append_jsonl, read_jsonl

from trip.extract import TRUNCATED
from trip.models import LLMUnavailable, Message
from trip.ports import ChatModel
from trip.prompts import JUDGE_PROMPT, format_judge_input

MAX_TOKENS = 700

logger = logging.getLogger(__name__)


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    critique: str  # first on purpose: the schema order makes the model argue before deciding
    consistent: bool


class CachedVerdict(BaseModel):
    key: str
    model: str  # readable in the file; the key already depends on it
    verdict: JudgeVerdict


def cache_key(model: str, template: str, payload: str) -> str:
    """Changes with the judge model, the prompt template or the input."""
    # JSON keeps the three parts apart: ("ab", "c") and ("a", "bc") must differ.
    source = json.dumps([model, template, payload], ensure_ascii=False)
    return hashlib.sha256(source.encode()).hexdigest()


class VerdictCache:
    """Append-only file of verdicts. Only usable verdicts are stored, never failures.

    A "-latest" model alias that starts pointing to a new model keeps its old verdicts.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._entries = {e.key: e.verdict for e in read_jsonl(path, CachedVerdict)}

    def get(self, key: str) -> JudgeVerdict | None:
        return self._entries.get(key)

    def put(self, key: str, model: str, verdict: JudgeVerdict) -> None:
        append_jsonl(self._path, [CachedVerdict(key=key, model=model, verdict=verdict)])
        self._entries[key] = verdict


class Judge:
    def __init__(self, llm: ChatModel, *, model: str, cache: VerdictCache) -> None:
        """`model` must name the model behind `llm`: it is part of the cache key."""
        self._llm = llm
        self._model = model
        self._cache = cache
        # The schema and its field descriptions steer the reply as much as the prompt does.
        schema = json.dumps(JudgeVerdict.model_json_schema(), sort_keys=True)
        self._template = f"{JUDGE_PROMPT}\n{schema}"
        self.calls = 0  # paid calls made, i.e. not answered by the cache

    async def verdict(self, case: JudgeCase) -> JudgeVerdict | None:
        """None if no usable verdict can be obtained; the reason is logged."""
        payload = _payload(case)
        key = cache_key(self._model, self._template, payload)
        if cached := self._cache.get(key):
            return cached

        messages: list[Message] = [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": payload},
        ]
        self.calls += 1
        try:
            reply = await self._llm.complete(
                messages, max_tokens=MAX_TOKENS, response_schema=JudgeVerdict
            )
        except LLMUnavailable as exc:
            logger.warning("no verdict for %r: %s", case.question, exc)
            return None
        if reply.finish_reason in TRUNCATED:
            logger.warning("truncated verdict for %r (%s)", case.question, reply.finish_reason)
            return None
        try:
            verdict = JudgeVerdict.model_validate_json(reply.text)
        except ValidationError as exc:
            logger.warning("unusable verdict for %r: %s", case.question, exc)
            return None
        self._cache.put(key, self._model, verdict)
        return verdict

    async def verdicts(
        self, cases: Sequence[JudgeCase], *, concurrency: int
    ) -> list[JudgeVerdict | None]:
        """One verdict per case, in order. Identical cases are judged once."""
        semaphore = asyncio.Semaphore(concurrency)

        async def one(case: JudgeCase) -> JudgeVerdict | None:
            async with semaphore:
                return await self.verdict(case)

        async with asyncio.TaskGroup() as tg:
            tasks = {
                payload: tg.create_task(one(case))
                for payload, case in {_payload(c): c for c in cases}.items()
            }
        return [tasks[_payload(case)].result() for case in cases]


def _payload(case: JudgeCase) -> str:
    return format_judge_input(case.question, case.location, case.forecasts, case.answer)

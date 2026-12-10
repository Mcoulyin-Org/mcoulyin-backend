"""Every agent LLM call goes through a ``Budget``: bounded, counted into the trace."""

import json
import re

from workbench.agent.deps import Generator
from workbench.legal.models import Trace
from workbench.llm.client import GenerationResult

_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class Budget:
    """Counts LLM calls and tokens into the trace; refuses a call past the limit."""

    def __init__(self, trace: Trace, limit: int) -> None:
        self.trace = trace
        self.limit = limit
        self.used = 0

    @property
    def left(self) -> int:
        return self.limit - self.used

    async def call(self, generator: Generator, system: str, user: str) -> GenerationResult:
        if self.left <= 0:
            raise RuntimeError("LLM call budget spent")
        result = await generator.generate(system, user)
        self.used += result.usage.llm_calls
        self.trace.prompt_tokens += result.usage.prompt_tokens
        self.trace.completion_tokens += result.usage.completion_tokens
        return result


def json_object(reply: str | None) -> dict | None:
    """The first ``{…}`` object in a model reply (fences and prose around it are ignored)."""
    found = _OBJECT.search(reply or "")
    if found is None:
        return None
    try:
        data = json.loads(found.group())
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None

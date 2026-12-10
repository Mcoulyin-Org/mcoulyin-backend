"""What the agents need from the outside: passage retrieval and the LLM.

The runner and the UI call ``configure(AgentDeps(...))`` once at startup, then ``solve``; tests
pass their own. Until something is configured, the agents refuse (the answer file stays valid).
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from workbench.llm.client import GenerationResult
from workbench.llm.rewrite import QueryRewriter
from workbench.retrieval.passages import PassageRetriever


class Generator(Protocol):
    """One LLM call: the provider chain, the gateway, or a test fake."""

    async def generate(self, system: str, user: str) -> GenerationResult: ...


@dataclass
class AgentDeps:
    retriever: PassageRetriever
    generator: Generator
    rewriter: QueryRewriter | None = None  # None: retrieve with the question as asked
    rewrite_generator: Generator | None = None  # cheaper model for the rewrite; None: generator
    model: str = "unknown/unknown"  # "provider/model", written to the trace
    verify: bool = True  # check each cited claim against its passages (1 call); off for A/B
    # A check task's file -> [(page, text)]; None: the ingest reader (xberg + OCR)
    read_document: Callable[[Path], Awaitable[list[tuple[int | None, str]]]] | None = None


_deps: AgentDeps | None = None


def configure(deps: AgentDeps | None) -> None:
    """Set (or, with None, clear) what ``solve`` uses when it is not given deps."""
    global _deps
    _deps = deps


def configured() -> AgentDeps | None:
    return _deps

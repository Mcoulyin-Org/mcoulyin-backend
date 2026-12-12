"""``solve(task) -> (AnswerRecord, Trace)``: route a task to its agent, never raise.

The runner and the UI both call this and nothing else, so it carries the "always a valid
record" promise: whatever goes wrong inside an agent, the caller gets a refused record and a
trace that says why. Once ``deps.configure`` has run, questions go to the Q&A agent, documents
to the check agent and briefs to the drafting agent; until then every task is refused.
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Protocol

import structlog
from pydantic import PrivateAttr

from workbench.agent.check import check_document
from workbench.agent.deps import AgentDeps, configured
from workbench.agent.draft import draft_document
from workbench.agent.language import script_language
from workbench.agent.qa import answer_question
from workbench.legal.models import AnswerRecord, Language, Task, TaskKind, Trace, TraceStep

log = structlog.get_logger(__name__)

# The trace's model until an agent that calls the LLM sets it.
NO_MODEL = "none/none"

REFUSAL_NOT_CONFIGURED: dict[Language, str] = {
    "fr": "Le service n'est pas configuré : la tâche n'a pas pu être traitée.",
    "ar": "الخدمة غير مهيأة: تعذرت معالجة المهمة.",
}
REFUSAL_ERROR: dict[Language, str] = {
    "fr": "Une erreur interne a empêché de traiter cette tâche.",
    "ar": "حال خطأ داخلي دون معالجة هذه المهمة.",
}


class HistoryMessage(Protocol):
    role: str
    content: str


Agent = Callable[[Task, Trace, Path | None, AgentDeps | None], Awaitable[AnswerRecord]]
StepCallback = Callable[[TraceStep], Awaitable[None]]

# How long ``solve`` waits, once the task is done, for the callback to take the last steps.
STEP_DRAIN_SECONDS = 5.0


class _LiveTrace(Trace):
    """A trace that also queues each step as it is added, for ``solve(on_step=...)``."""

    _queue: "asyncio.Queue[TraceStep | None]" = PrivateAttr(default_factory=asyncio.Queue)

    def add(self, kind, title, **fields) -> TraceStep:
        step = super().add(kind, title, **fields)
        self._queue.put_nowait(step)
        return step


async def _deliver(trace: _LiveTrace, on_step: StepCallback) -> None:
    """Hand each step to ``on_step`` in order. A callback that raises is logged, never fatal."""
    while (step := await trace._queue.get()) is not None:
        try:
            await on_step(step)
        except Exception as exc:  # a UI bug must not break the task
            log.warning(
                "agent.on_step_failed",
                task_id=trace.task_id,
                step=step.index,
                error=type(exc).__name__,
            )


def task_language(task: Task) -> Language:
    """The language the answer is written in: Arabic if the task is in Arabic, else French.

    English (or anything else) maps to French: the brief asks for FR and AR answers only.
    A document task without an instruction starts in French; the check agent switches to the
    document's language once it has read it.
    """
    return script_language(" ".join(t for t in (task.question, task.brief, task.instruction) if t))


def _fact_pairs(facts: Sequence[object]) -> tuple[tuple[str, str], ...]:
    """(question, answer) of each fact, from objects or mappings; blank answers left out."""
    pairs = []
    for fact in facts:
        get = fact.get if isinstance(fact, dict) else lambda key, f=fact: getattr(f, key, "")
        question, answer = str(get("question") or "").strip(), str(get("answer") or "").strip()
        if answer:
            pairs.append((question, answer))
    return tuple(pairs)


def _configured_only(agent) -> Agent:
    """Refuse (``fallback``) when no retriever or LLM is configured, else run ``agent``."""

    async def run(
        task: Task,
        trace: Trace,
        base_dir: Path | None,
        deps: AgentDeps | None,
        **context,
    ) -> AnswerRecord:
        if deps is None:
            trace.add("error", "No retriever or LLM configured: refused")
            trace.outcome = "fallback"
            return AnswerRecord.refusal(task.id, REFUSAL_NOT_CONFIGURED[trace.language])
        return await agent(task, trace, base_dir, deps, **context)

    return run


async def _question(
    task: Task,
    trace: Trace,
    base_dir: Path | None,
    deps,
    *,
    history: Sequence[HistoryMessage] = (),
    facts: Sequence[tuple[str, str]] = (),
    pinned: Sequence[str] = (),
) -> AnswerRecord:
    return await answer_question(task, trace, deps, history=history, facts=facts, pinned=pinned)


async def _document(
    task: Task,
    trace: Trace,
    base_dir: Path | None,
    deps,
    *,
    history: Sequence[HistoryMessage] = (),
    facts: Sequence[tuple[str, str]] = (),
    pinned: Sequence[str] = (),
) -> AnswerRecord:
    return await check_document(task, trace, base_dir, deps, facts=facts, pinned=pinned)


async def _brief(
    task: Task,
    trace: Trace,
    base_dir: Path | None,
    deps,
    *,
    history: Sequence[HistoryMessage] = (),
    facts: Sequence[tuple[str, str]] = (),
    pinned: Sequence[str] = (),
) -> AnswerRecord:
    return await draft_document(
        task, trace, base_dir, deps, history=history, facts=facts, pinned=pinned
    )


AGENTS: dict[TaskKind, Agent] = {
    "question": _configured_only(_question),
    "document": _configured_only(_document),
    "brief": _configured_only(_brief),
}


async def solve(
    task: Task,
    *,
    base_dir: Path | None = None,
    deps: AgentDeps | None = None,
    on_step: StepCallback | None = None,
    history: Sequence[HistoryMessage] = (),
    facts: Sequence[object] = (),
    passages: Sequence[str] = (),
) -> tuple[AnswerRecord, Trace]:
    """Solve one task. Never raises: any failure becomes a refused record.

    ``base_dir`` is the task file's directory; a document task's ``files/…`` path is resolved
    against it (the current directory when None). ``deps`` defaults to what
    ``workbench.agent.configure`` set. ``on_step`` (the UI's live view) is awaited once per
    step, in order, as the agent adds it, the last one included, all before ``solve`` returns.
    It runs beside the agent, so a slow callback never slows the task; one that raises is
    logged and skipped, and one still busy ``STEP_DRAIN_SECONDS`` after the task ends is
    cancelled. The returned trace is the same either way.

    ``facts`` and ``passages`` come from a scenario tree leaf: the user's answers along the
    path (``{question, answer}`` objects or mappings), given to the agent as the user's
    situation and never cited, and the passage IDs its questions relied on, put first.
    """
    context: dict = {}
    if history:
        context["history"] = history
    if pairs := _fact_pairs(facts):
        context["facts"] = pairs
    if passages:
        context["pinned"] = tuple(passages)
    start = time.perf_counter()
    try:
        language = task_language(task)
    except Exception:  # language detection must not cost us the record
        log.exception("agent.language_failed", task_id=task.id)
        language = "fr"
    fields = {"task_id": task.id, "task_kind": task.kind, "language": language, "model": NO_MODEL}
    if on_step is None:
        return await _solve(task, Trace(**fields), base_dir, deps, start, context)
    live = _LiveTrace(**fields)
    delivery = asyncio.create_task(_deliver(live, on_step))
    try:
        record, trace = await _solve(task, live, base_dir, deps, start, context)
    except BaseException:  # cancelled (the runner's timeout): stop delivering too
        delivery.cancel()
        raise
    live._queue.put_nowait(None)
    try:
        await asyncio.wait_for(delivery, STEP_DRAIN_SECONDS)
    except TimeoutError:
        log.warning("agent.on_step_timeout", task_id=task.id)
    return record, Trace(**{name: getattr(trace, name) for name in Trace.model_fields})


async def _solve(
    task: Task,
    trace: Trace,
    base_dir: Path | None,
    deps: AgentDeps | None,
    start: float,
    context: dict | None = None,
) -> tuple[AnswerRecord, Trace]:
    try:
        agent_fn = AGENTS[task.kind]
        record = await agent_fn(task, trace, base_dir, deps or configured(), **(context or {}))  # type: ignore[call-arg]
        if record.id != task.id:
            raise ValueError(f"agent returned a record for {record.id!r}")
    except Exception as exc:
        log.exception("agent.failed", task_id=task.id, kind=task.kind)
        trace.add("error", f"{type(exc).__name__}: agent failed", detail={"error": repr(exc)[:300]})
        trace.outcome = "error"
        record = AnswerRecord.refusal(task.id, REFUSAL_ERROR[trace.language])
    trace.llm_calls = sum(step.llm_calls for step in trace.steps)
    trace.duration_ms = int((time.perf_counter() - start) * 1000)
    return record, trace

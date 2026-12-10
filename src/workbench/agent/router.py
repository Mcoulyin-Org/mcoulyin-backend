"""``solve(task) -> (AnswerRecord, Trace)``: route a task to its agent, never raise.

The runner and the UI both call this and nothing else, so it carries the "always a valid
record" promise: whatever goes wrong inside an agent, the caller gets a refused record and a
trace that says why. Questions go to the Q&A agent and documents to the check agent once
``deps.configure`` has run; the brief agent is a stub for now and refuses.
"""

import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import structlog

from workbench.agent.check import check_document
from workbench.agent.deps import AgentDeps, configured
from workbench.agent.qa import answer_question
from workbench.legal.models import AnswerRecord, Language, Task, TaskKind, Trace
from workbench.text.lang import detect_language

log = structlog.get_logger(__name__)

# No LLM call was made: the stubs answer without one.
NO_MODEL = "none/none"

REFUSAL_UNAVAILABLE: dict[Language, str] = {
    "fr": "Cette tâche ne peut pas être traitée pour le moment.",
    "ar": "لا يمكن معالجة هذه المهمة في الوقت الحالي.",
}
REFUSAL_NOT_CONFIGURED: dict[Language, str] = {
    "fr": "Le service n'est pas configuré : la tâche n'a pas pu être traitée.",
    "ar": "الخدمة غير مهيأة: تعذرت معالجة المهمة.",
}
REFUSAL_ERROR: dict[Language, str] = {
    "fr": "Une erreur interne a empêché de traiter cette tâche.",
    "ar": "حال خطأ داخلي دون معالجة هذه المهمة.",
}

Agent = Callable[[Task, Trace, Path | None, AgentDeps | None], Awaitable[AnswerRecord]]


def task_language(task: Task) -> Language:
    """The language the answer is written in: Arabic if the task is in Arabic, else French.

    English (or anything else) maps to French: the brief asks for FR and AR answers only.
    """
    text = " ".join(t for t in (task.question, task.brief, task.instruction) if t)
    return "ar" if text and detect_language(text) == "ar" else "fr"


async def _not_ready(
    task: Task, trace: Trace, base_dir: Path | None, deps: AgentDeps | None
) -> AnswerRecord:
    trace.add("answer", f"No {task.kind} agent yet: refused")
    trace.outcome = "refused"
    return AnswerRecord.refusal(task.id, REFUSAL_UNAVAILABLE[trace.language])


async def _question(
    task: Task, trace: Trace, base_dir: Path | None, deps: AgentDeps | None
) -> AnswerRecord:
    if deps is None:
        trace.add("error", "No retriever or LLM configured: refused")
        trace.outcome = "fallback"
        return AnswerRecord.refusal(task.id, REFUSAL_NOT_CONFIGURED[trace.language])
    return await answer_question(task, trace, deps)


async def _document(
    task: Task, trace: Trace, base_dir: Path | None, deps: AgentDeps | None
) -> AnswerRecord:
    if deps is None:
        trace.add("error", "No retriever or LLM configured: refused")
        trace.outcome = "fallback"
        return AnswerRecord.refusal(task.id, REFUSAL_NOT_CONFIGURED[trace.language])
    return await check_document(task, trace, base_dir, deps)


AGENTS: dict[TaskKind, Agent] = {
    "question": _question,
    "document": _document,
    "brief": _not_ready,
}


async def solve(
    task: Task, *, base_dir: Path | None = None, deps: AgentDeps | None = None
) -> tuple[AnswerRecord, Trace]:
    """Solve one task. Never raises: any failure becomes a refused record.

    ``base_dir`` is the task file's directory; a document task's ``files/…`` path is resolved
    against it (the current directory when None). ``deps`` defaults to what
    ``workbench.agent.configure`` set.
    """
    start = time.perf_counter()
    try:
        language = task_language(task)
    except Exception:  # language detection must not cost us the record
        log.exception("agent.language_failed", task_id=task.id)
        language = "fr"
    trace = Trace(task_id=task.id, task_kind=task.kind, language=language, model=NO_MODEL)
    try:
        record = await AGENTS[task.kind](task, trace, base_dir, deps or configured())
        if record.id != task.id:
            raise ValueError(f"agent returned a record for {record.id!r}")
    except Exception as exc:
        log.exception("agent.failed", task_id=task.id, kind=task.kind)
        trace.add("error", f"{type(exc).__name__}: agent failed", detail={"error": repr(exc)[:300]})
        trace.outcome = "error"
        record = AnswerRecord.refusal(task.id, REFUSAL_ERROR[language])
    trace.llm_calls = sum(step.llm_calls for step in trace.steps)
    trace.duration_ms = int((time.perf_counter() - start) * 1000)
    return record, trace

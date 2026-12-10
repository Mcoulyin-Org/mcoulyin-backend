"""``solve(task) -> (AnswerRecord, Trace)``: route a task to its agent, never raise.

The runner and the UI both call this and nothing else, so it carries the "always a valid
record" promise: whatever goes wrong inside an agent, the caller gets a refused record and a
trace that says why. The question, document and brief agents are stubs for now and refuse.
"""

import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import structlog

from workbench.legal.models import AnswerRecord, Language, Task, TaskKind, Trace
from workbench.text.lang import detect_language

log = structlog.get_logger(__name__)

# No LLM call was made: the stubs answer without one.
NO_MODEL = "none/none"

REFUSAL_UNAVAILABLE: dict[Language, str] = {
    "fr": "Cette tâche ne peut pas être traitée pour le moment.",
    "ar": "لا يمكن معالجة هذه المهمة في الوقت الحالي.",
}
REFUSAL_ERROR: dict[Language, str] = {
    "fr": "Une erreur interne a empêché de traiter cette tâche.",
    "ar": "حال خطأ داخلي دون معالجة هذه المهمة.",
}

Agent = Callable[[Task, Trace, Path | None], Awaitable[AnswerRecord]]


def task_language(task: Task) -> Language:
    """The language the answer is written in: Arabic if the task is in Arabic, else French.

    English (or anything else) maps to French: the brief asks for FR and AR answers only.
    """
    text = " ".join(t for t in (task.question, task.brief, task.instruction) if t)
    return "ar" if text and detect_language(text) == "ar" else "fr"


async def _not_ready(task: Task, trace: Trace, base_dir: Path | None) -> AnswerRecord:
    trace.add("answer", f"No {task.kind} agent yet: refused")
    trace.outcome = "refused"
    return AnswerRecord.refusal(task.id, REFUSAL_UNAVAILABLE[trace.language])


AGENTS: dict[TaskKind, Agent] = {
    "question": _not_ready,
    "document": _not_ready,
    "brief": _not_ready,
}


async def solve(task: Task, *, base_dir: Path | None = None) -> tuple[AnswerRecord, Trace]:
    """Solve one task. Never raises: any failure becomes a refused record.

    ``base_dir`` is the task file's directory; a document task's ``files/…`` path is resolved
    against it (the current directory when None).
    """
    start = time.perf_counter()
    try:
        language = task_language(task)
    except Exception:  # language detection must not cost us the record
        log.exception("agent.language_failed", task_id=task.id)
        language = "fr"
    trace = Trace(task_id=task.id, task_kind=task.kind, language=language, model=NO_MODEL)
    try:
        record = await AGENTS[task.kind](task, trace, base_dir)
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

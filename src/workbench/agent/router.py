"""``solve(task) -> (AnswerRecord, Trace)``: route a task to its agent, never raise.

The runner and the UI both call this and nothing else, so it carries the "always a valid
record" promise: whatever goes wrong inside an agent, the caller gets a refused record and a
trace that says why. Once ``deps.configure`` has run, questions go to the Q&A agent, documents
to the check agent and briefs to the drafting agent; until then every task is refused.
"""

import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import structlog

from workbench.agent.check import check_document
from workbench.agent.deps import AgentDeps, configured
from workbench.agent.draft import draft_document
from workbench.agent.qa import answer_question
from workbench.legal.models import AnswerRecord, Language, Task, TaskKind, Trace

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

Agent = Callable[[Task, Trace, Path | None, AgentDeps | None], Awaitable[AnswerRecord]]


_QUOTED = re.compile(r"«[^»]*»|“[^”]*”|\"[^\"]*\"")  # a quoted term from the other edition
_ARABIC_LETTER = re.compile("[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]")


def task_language(task: Task) -> Language:
    """The language the answer is written in: Arabic if the task is in Arabic, else French.

    English (or anything else) maps to French: the brief asks for FR and AR answers only.
    By script count outside quotes, not a language identifier: a French question quoting an
    Arabic term ("que signifie « خدمة مؤداة » ?") is still French, and the other way round.
    """
    text = " ".join(t for t in (task.question, task.brief, task.instruction) if t)
    letters = [ch for ch in _QUOTED.sub(" ", text) if ch.isalpha()]
    letters = letters or [ch for ch in text if ch.isalpha()]  # only a quote: count it
    arabic = sum(1 for ch in letters if _ARABIC_LETTER.match(ch))
    return "ar" if arabic > len(letters) - arabic else "fr"


def _configured_only(agent: Agent) -> Agent:
    """Refuse (``fallback``) when no retriever or LLM is configured, else run ``agent``."""

    async def run(
        task: Task, trace: Trace, base_dir: Path | None, deps: AgentDeps | None
    ) -> AnswerRecord:
        if deps is None:
            trace.add("error", "No retriever or LLM configured: refused")
            trace.outcome = "fallback"
            return AnswerRecord.refusal(task.id, REFUSAL_NOT_CONFIGURED[trace.language])
        return await agent(task, trace, base_dir, deps)

    return run


async def _question(task: Task, trace: Trace, base_dir: Path | None, deps) -> AnswerRecord:
    return await answer_question(task, trace, deps)


AGENTS: dict[TaskKind, Agent] = {
    "question": _configured_only(_question),
    "document": _configured_only(check_document),
    "brief": _configured_only(draft_document),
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

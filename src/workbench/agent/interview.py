"""The scenario tree's interview: ask the user, one question at a time, the facts that change
which rule applies, then hand the leaf to the Q&A, draft or check agent with those facts.

Stateless: the UI keeps the tree and sends the root, the path from the root to the current
node, and the passage IDs the previous step returned. The first node searches (the Q&A
rewrite and search for a question, the brief plan's queries for a brief, the finding's own
passages and rule for a finding); later nodes reuse the passages and cost one LLM call, a
second one only when the first reply was ungrounded or asked to search a new subject.

Every question is grounded: its ``why`` cites ``[S#]`` labels that ``render_legal`` turns into
citations from passage metadata. A question without a valid label is dropped; after one retry
the step is ``ready``. The user's answers go into the prompt as their own statements, never as
a source of law.
"""

import time
from typing import Any, Literal

import structlog
from pydantic import BaseModel, Field

from workbench.agent.budget import Budget, json_object
from workbench.agent.deps import AgentDeps, configured
from workbench.agent.draft import TEXT as DRAFT_TEXT
from workbench.agent.draft import plan_brief
from workbench.agent.language import script_language
from workbench.agent.qa import _arms, _rewrite, _search, named_articles, named_texts
from workbench.answer import render_legal, strip_labels
from workbench.legal.models import Citation, Language, Passage, TaskKind, Trace
from workbench.llm.prompts import build_interview_prompt
from workbench.retrieval.passages import PassageFilter

log = structlog.get_logger(__name__)

MAX_DEPTH = 6  # answers on a path before the step is ``ready`` whatever the model says
# The first node: the rewrite or the brief plan, the question, one retry. Later nodes: 2.
MAX_LLM_CALLS = 3
MAX_PASSAGES = 40  # kept across the tree (the API's limit on what the UI sends back)
MAX_CHOICES = 4
MAX_QUESTION_CHARS = 300
MAX_CHOICE_CHARS = 80

RootKind = Literal["question", "brief", "finding"]
ReadyReason = Literal["settled", "depth", "ungrounded", "no_passages", "unavailable", "error"]
_TASK_KINDS: dict[str, TaskKind] = {
    "question": "question",
    "brief": "brief",
    "finding": "document",
}


class InterviewRoot(BaseModel):
    """Where the tree starts: a question, a brief, or a finding of a check report."""

    kind: RootKind
    text: str
    finding: dict[str, Any] | None = None  # the check report's finding: rule, issue, passages


class PathStep(BaseModel):
    """One answered node, from the root down."""

    question_id: str
    question: str
    answer: str
    choice_id: str | None = None
    # The labels the question offered, when the UI sends them: the answer rules the others out
    # ("Autre" means none of them), which the answer alone doesn't say.
    choices: list[str] = Field(default_factory=list)


class Choice(BaseModel):
    id: str
    label: str


class InterviewQuestion(BaseModel):
    id: str
    text: str
    choices: list[Choice]
    free_text: bool
    why: str  # the rule that makes the fact matter, with references from passage metadata
    citations: list[Citation]
    passages: list[str]  # the passages ``why`` cites


class Fact(BaseModel):
    question: str
    answer: str


class InterviewStep(BaseModel):
    """The next node: a question, or ``ready`` with the facts the path established.

    ``passages`` is what the UI sends back on the next call. ``reason`` says why a step is
    ``ready``: only ``settled`` and ``depth`` (and every ``question``) are grounded results.
    """

    type: Literal["question", "ready"]
    question: InterviewQuestion | None = None
    facts: list[Fact] | None = None
    passages: list[str] = Field(default_factory=list)
    reason: ReadyReason | None = None

    @property
    def grounded(self) -> bool:
        return self.type == "question" or self.reason in ("settled", "depth")


async def next_question(
    root: InterviewRoot,
    path: list[PathStep],
    passages: list[str],
    deps: AgentDeps | None = None,
    *,
    trace: Trace | None = None,
) -> InterviewStep:
    """The next question on ``path``, or ``ready``. Never raises: a failure is ``ready``."""
    language = script_language(request_text(root))
    deps = deps or configured()
    trace = trace or Trace(
        task_id="interview",
        task_kind=_TASK_KINDS[root.kind],
        language=language,
        model=deps.model if deps else "none/none",
    )
    if len(path) >= MAX_DEPTH:
        trace.add("answer", f"Interview: depth {len(path)} reached, ready")
        return _ready(path, passages, "depth")
    if deps is None:
        trace.add("error", "No retriever or LLM configured: ready")
        return _ready(path, passages, "unavailable")
    try:
        return await _next(root, path, passages, deps, trace, language)
    except Exception as exc:  # the UI then runs the leaf with the facts it has
        log.exception("interview.failed", kind=root.kind, depth=len(path))
        trace.add("error", f"{type(exc).__name__}: interview failed")
        return _ready(path, passages, "error")


async def _next(
    root: InterviewRoot,
    path: list[PathStep],
    given: list[str],
    deps: AgentDeps,
    trace: Trace,
    language: Language,
) -> InterviewStep:
    budget = Budget(trace, MAX_LLM_CALLS)
    hints: list[str] = []
    found = await deps.retriever.get(given) if given else {}
    passages = list(found.values())
    if not passages:
        passages, hints = await _first_search(root, deps, budget, trace, language)
    if not passages:
        trace.add("answer", "Interview: no passages found, ready")
        return _ready(path, [], "no_passages")

    answers = [(s.question, _answer(s)) for s in path]
    question_id = f"q{len(path) + 1}"
    searched = False
    dropped = 0
    while budget.left > 0 and dropped < 2:  # a dropped question is retried once
        started = time.perf_counter()
        system, user = build_interview_prompt(
            root.kind, request_text(root), answers, language, passages, hints=hints
        )
        result = await budget.call(deps.generator, system, user)
        if not result.ok:
            trace.add(
                "error",
                f"Interview call failed: {result.error}",
                detail={"error": result.error},
                llm_calls=result.usage.llm_calls,
                duration_ms=_ms(started),
            )
            return _ready(path, _ids(passages), "unavailable")
        data = json_object(result.text) or {}
        kind = data.get("type")
        query = str(data.get("query") or "").strip()[:300]
        if kind == "ready":
            trace.add(
                "answer",
                "Interview: the facts settle the rule, ready",
                llm_calls=result.usage.llm_calls,
                duration_ms=_ms(started),
            )
            return _ready(path, _ids(passages), "settled")
        if kind == "search" and query and not searched:
            searched = True
            trace.add("plan", "Interview: new subject, search again", detail={"query": query})
            more = await _search(deps, query, [], None, 2, trace)
            ids = {p.passage_id for p in passages}
            passages = (passages + [p for p in more if p.passage_id not in ids])[:MAX_PASSAGES]
            continue
        twins = await deps.retriever.twins(passages)
        question = _question(data, question_id, passages, language, twins)
        trace.add(
            "plan",
            f"Interview: ask {question_id}"
            if question
            else "Interview: reply dropped (no grounded question)",
            detail={"question": question.model_dump() if question else None, "reply": kind},
            passages=question.passages if question else [],
            llm_calls=result.usage.llm_calls,
            duration_ms=_ms(started),
        )
        if question:
            return InterviewStep(type="question", question=question, passages=_ids(passages))
        dropped += 1
    return _ready(path, _ids(passages), "ungrounded")


async def _first_search(
    root: InterviewRoot, deps: AgentDeps, budget: Budget, trace: Trace, language: Language
) -> tuple[list[Passage], list[str]]:
    """The passages the tree works with, and for a brief the facts its plan found missing."""
    text = request_text(root)
    if root.kind == "brief":
        plan = await plan_brief(root.text, DRAFT_TEXT[language]["instruction"], deps, budget)
        arms = [(q, None) for q in plan.queries]
        return await _search(deps, root.text, arms, None, 1, trace), plan.missing
    if root.kind == "finding":
        finding = root.finding or {}
        ids = [i for i in finding.get("passages") or [] if isinstance(i, str)]
        pinned = list((await deps.retriever.get(ids)).values()) if ids else []
        return await _search(deps, text, [], None, 1, trace, carried=pinned), []
    rewrite = await _rewrite(deps, text, trace, budget)
    arms = _arms(rewrite, text)
    keys = named_texts(" ".join([text, *(t for t, _ in arms)]))
    where = PassageFilter(text_keys=keys, amending=True) if keys else None
    found = await _search(deps, text, arms, where, 1, trace, named_articles(text))
    if not found and where is not None:
        found = await _search(deps, text, arms, None, 2, trace)
    return found, []


def _question(
    data: dict[str, Any],
    question_id: str,
    passages: list[Passage],
    language: Language,
    twins: dict[str, Passage],
) -> InterviewQuestion | None:
    """The model's question, or None when it is not grounded or not usable."""
    if data.get("type") != "question":
        return None
    text = strip_labels(str(data.get("text") or "")).strip()
    if not text or len(text) > MAX_QUESTION_CHARS or script_language(text) != language:
        return None
    labels: list[str] = []
    for item in data.get("choices") or []:
        label = item.get("label") if isinstance(item, dict) else item
        label = strip_labels(str(label or "")).strip()
        if label and len(label) <= MAX_CHOICE_CHARS and label not in labels:
            labels.append(label)
    labels = labels[:MAX_CHOICES]
    free_text = data.get("free_text") is not False
    if len(labels) < 2:
        labels, free_text = [], True
    rendered = render_legal(str(data.get("why") or ""), passages, language, twins)
    if not rendered.grounded:
        return None
    return InterviewQuestion(
        id=question_id,
        text=text,
        choices=[Choice(id=f"c{n}", label=label) for n, label in enumerate(labels, start=1)],
        free_text=free_text,
        why=rendered.answer,
        citations=rendered.citations,
        passages=rendered.passages,
    )


def request_text(root: InterviewRoot) -> str:
    """The root as the prompt shows it: a finding adds its rule and issue to the text."""
    if root.kind != "finding" or not root.finding:
        return root.text
    parts = [root.text]
    for key in ("rule", "issue"):
        value = root.finding.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    return "\n".join(p for p in parts if p.strip())


def _answer(step: PathStep) -> str:
    """The answer as the prompt shows it: with the choices it was picked from, if any."""
    others = [c for c in step.choices if c.strip() and c.strip() != step.answer.strip()]
    if not step.choice_id or not others:
        return step.answer
    return f"{step.answer} (chosen instead of: {' / '.join(o.strip() for o in others)})"


def _ready(path: list[PathStep], passages: list[str], reason: ReadyReason) -> InterviewStep:
    return InterviewStep(
        type="ready",
        facts=[Fact(question=s.question, answer=s.answer) for s in path],
        passages=list(passages),
        reason=reason,
    )


def _ids(passages: list[Passage]) -> list[str]:
    return [p.passage_id for p in passages][:MAX_PASSAGES]


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)

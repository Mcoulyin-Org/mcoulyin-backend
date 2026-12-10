"""The question agent: rewrite -> retrieve -> answer -> render (PRD FR-3, FR-5).

Bounded: at most ``MAX_ROUNDS`` retrieval rounds and ``MAX_LLM_CALLS`` LLM calls per question.
One optional rewrite call gives a standalone query and its FR/AR/EN translations (each one a
dense arm). A question that names a text ("décret exécutif n° 19-379") is searched in that text
first. The answer call sees whole articles; a ``NOT_FOUND`` after a filtered round earns one
unfiltered round. The verifier then drops the claims their passages do not state (one call).
The model only picks ``[S#]`` labels: ``render_legal`` writes the citations.
"""

import re
import time

import structlog

from workbench.agent.deps import AgentDeps, Generator
from workbench.agent.verify import verify_reply
from workbench.answer import LegalAnswer, render_legal
from workbench.legal.models import TYPE_CODES, AnswerRecord, Language, Passage, Task, Trace
from workbench.llm.client import GenerationResult
from workbench.llm.prompts import build_qa_prompt
from workbench.llm.rewrite import QueryRewrite
from workbench.retrieval.passages import PassageFilter, PassageHit

log = structlog.get_logger(__name__)

MAX_ROUNDS = 3
MAX_LLM_CALLS = 5
MAX_CONTEXT_PASSAGES = 12  # whole articles can add parts beyond the top 8 hits

NOT_FOUND_REASON: dict[Language, str] = {
    "fr": "Les textes du Journal officiel de notre collection ne permettent pas de répondre "
    "à cette question.",
    "ar": "لا تسمح نصوص الجريدة الرسمية في مجموعتنا بالإجابة عن هذا السؤال.",
}
UNAVAILABLE_REASON: dict[Language, str] = {
    "fr": "Le service de génération est indisponible : la question n'a pas pu être traitée.",
    "ar": "خدمة التوليد غير متاحة: تعذرت معالجة السؤال.",
}

# A text named in the question, e.g. "décret exécutif n° 19-379" / "المرسوم التنفيذي رقم 19-379".
_FR_TYPES = {
    "loi organique": "loi_organique",
    "loi": "loi",
    "ordonnance": "ordonnance",
    "décret présidentiel": "decret_presidentiel",
    "décret exécutif": "decret_executif",
    "décret législatif": "decret_legislatif",
}
_AR_TYPES = {
    "القانون العضوي": "loi_organique",
    "قانون عضوي": "loi_organique",
    "القانون": "loi",
    "قانون": "loi",
    "الأمر": "ordonnance",
    "أمر": "ordonnance",
    "المرسوم الرئاسي": "decret_presidentiel",
    "مرسوم رئاسي": "decret_presidentiel",
    "المرسوم التنفيذي": "decret_executif",
    "مرسوم تنفيذي": "decret_executif",
    "المرسوم التشريعي": "decret_legislatif",
    "مرسوم تشريعي": "decret_legislatif",
}
_NUMBER = r"(\d{2})\s*[-‐–/]\s*(\d{1,4})"


def _alternation(names) -> str:
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


_FR_NAMED_RE = re.compile(
    rf"\b({_alternation(_FR_TYPES)})\s+n\s*[°ºo]?\.?\s*{_NUMBER}", re.IGNORECASE
)
_AR_NAMED_RE = re.compile(rf"({_alternation(_AR_TYPES)})\s+رقم\s*{_NUMBER}")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def named_texts(question: str) -> tuple[str, ...]:
    """``text_key`` candidates of the texts a question names by type and number.

    The number is the user's, used only to filter the search, never as a citation. "20-7" and
    "20-07" are both tried, since users drop or add the leading zero.
    """
    text = question.translate(_ARABIC_DIGITS)
    keys: dict[str, None] = {}
    for pattern, types in ((_FR_NAMED_RE, _FR_TYPES), (_AR_NAMED_RE, _AR_TYPES)):
        for found in pattern.finditer(text):
            name = found.group(1).lower() if types is _FR_TYPES else found.group(1)
            code = TYPE_CODES[types[name]]
            year, number = found.group(2), found.group(3)
            for variant in (number, number.lstrip("0") or "0", number.zfill(2)):
                keys.setdefault(f"{code}-{year}-{variant}")
    return tuple(keys)


def _arms(rewrite: QueryRewrite | None, question: str) -> list[tuple[str, Language | None]]:
    """Extra dense arms: the standalone query, then each translation in its own language."""
    if rewrite is None:
        return []
    arms: list[tuple[str, Language | None]] = []
    seen = {question.strip().casefold()}
    translations = [(text, lang) for lang, text in rewrite.translations.items()]
    for text, language in [(rewrite.query, None), *translations]:
        if text.strip().casefold() in seen:
            continue
        seen.add(text.strip().casefold())
        arms.append((text, language if language in ("fr", "ar") else None))
    return arms


class _Budget:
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


async def _rewrite(
    deps: AgentDeps, question: str, trace: Trace, budget: _Budget
) -> QueryRewrite | None:
    if deps.rewriter is None:
        return None
    started = time.perf_counter()
    before = budget.used
    generator = deps.rewrite_generator or deps.generator
    outcome = await deps.rewriter.rewrite(_Counted(generator, budget), question, None)
    trace.add(
        "plan",
        "Rewrite the question for search" + ("" if outcome.rewrite else " (failed: as asked)"),
        detail={
            "query": outcome.rewrite.query if outcome.rewrite else None,
            "translations": outcome.rewrite.translations if outcome.rewrite else {},
            "error": outcome.error,
        },
        llm_calls=outcome.usage.llm_calls,
        duration_ms=_ms(started),
    )
    budget.used = before + outcome.usage.llm_calls  # a timed-out call still counts
    return outcome.rewrite


class _Counted:
    """A generator whose calls go through the budget (the rewriter calls it directly)."""

    def __init__(self, generator: Generator, budget: _Budget) -> None:
        self.generator = generator
        self.budget = budget

    async def generate(self, system: str, user: str) -> GenerationResult:
        return await self.budget.call(self.generator, system, user)


async def _search(
    deps: AgentDeps,
    question: str,
    arms: list[tuple[str, Language | None]],
    where: PassageFilter | None,
    round_no: int,
    trace: Trace,
) -> list[Passage]:
    started = time.perf_counter()
    hits: list[PassageHit] = await deps.retriever.retrieve(question, arms=arms, where=where)
    passages = (await deps.retriever.expand(hits))[:MAX_CONTEXT_PASSAGES]
    scope = f" in {', '.join(where.text_keys)}" if where else ""
    trace.add(
        "search",
        f"Search round {round_no}{scope}: {len(hits)} passages, {len(passages)} after expansion",
        detail={
            "query": question,
            "arms": [{"text": t, "language": lang} for t, lang in arms],
            "filter": list(where.text_keys) if where else [],
            "hits": [{"id": h.passage.passage_id, "score": round(h.score, 4)} for h in hits],
        },
        passages=[p.passage_id for p in passages],
        duration_ms=_ms(started),
    )
    return passages


async def answer_question(task: Task, trace: Trace, deps: AgentDeps) -> AnswerRecord:
    """Answer one question task within the round and call budgets."""
    question = " ".join(t for t in (task.question, task.instruction) if t)
    language = trace.language
    trace.model = deps.model
    budget = _Budget(trace, MAX_LLM_CALLS)
    rewrite = await _rewrite(deps, question, trace, budget)
    arms = _arms(rewrite, question)
    keys = named_texts(" ".join([question, *(t for t, _ in arms)]))
    scopes: list[PassageFilter | None] = [PassageFilter(text_keys=keys)] if keys else []
    scopes.append(None)

    reason = NOT_FOUND_REASON[language]
    for round_no, where in enumerate(scopes[:MAX_ROUNDS], start=1):
        passages = await _search(deps, question, arms, where, round_no, trace)
        if not passages:
            continue  # nothing in that scope: widen without spending a call
        if budget.left <= 0:
            break
        twins = await deps.retriever.twins(passages)
        system, user = build_qa_prompt(question, language, passages)
        started = time.perf_counter()
        result = await budget.call(deps.generator, system, user)
        if not result.ok:
            trace.add(
                "error",
                f"Answer call failed: {result.error}",
                detail={"error": result.error, "provider": result.provider},
                llm_calls=result.usage.llm_calls,
                duration_ms=_ms(started),
            )
            trace.outcome = "fallback"
            return AnswerRecord.refusal(task.id, UNAVAILABLE_REASON[language])
        rendered = render_legal(result.text or "", passages, language, twins)
        trace.add(
            "answer",
            "Answer: not found in these passages"
            if rendered.not_found
            else f"Answer citing {len(rendered.citations)} article(s)",
            detail={
                "not_found": rendered.not_found,
                "invalid_labels": rendered.invalid_labels,
                "citations": [c.model_dump() for c in rendered.citations],
                "provider": result.provider,
            },
            passages=rendered.passages,
            llm_calls=result.usage.llm_calls,
            duration_ms=_ms(started),
        )
        if rendered.not_found:
            reason = rendered.answer or reason
            continue  # a filtered round may have been too narrow: widen
        if not rendered.citations:
            break  # an answer without a citable source is not given (FR-3)
        if deps.verify and budget.left > 0:
            rendered = await _verify(deps, result.text or "", passages, twins, trace, budget)
            if not rendered.citations:
                continue  # no cited claim held up: widen if a round is left, else refuse
        trace.outcome = "answered"
        return AnswerRecord(
            id=task.id,
            answer=rendered.answer,
            refused=False,
            citations=rendered.citations,
            passages=rendered.passages,
        )
    trace.outcome = "refused"
    return AnswerRecord.refusal(task.id, reason)


async def _verify(
    deps: AgentDeps,
    reply: str,
    passages: list[Passage],
    twins: dict[str, Passage],
    trace: Trace,
    budget: _Budget,
) -> LegalAnswer:
    """Drop the claims their passages do not state, then render what is left."""
    started = time.perf_counter()
    checked = await verify_reply(
        reply, passages, lambda system, user: budget.call(deps.generator, system, user)
    )
    rendered = render_legal(checked.reply, passages, trace.language, twins)
    if checked.error:
        title = f"Verify: skipped ({checked.error}), answer kept"
    elif checked.dropped:
        title = f"Verify: dropped {len(checked.dropped)} of {checked.checked} claim(s)"
    else:
        title = f"Verify: all {checked.checked} claim(s) supported"
    trace.add(
        "verify",
        title,
        detail={
            "checked": checked.checked,
            "dropped": checked.dropped,
            "error": checked.error,
            "citations": [c.model_dump() for c in rendered.citations],
        },
        passages=rendered.passages,
        llm_calls=checked.usage.llm_calls,
        duration_ms=_ms(started),
    )
    return rendered


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)

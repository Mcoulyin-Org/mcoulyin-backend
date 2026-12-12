"""The question agent: rewrite -> retrieve -> answer -> render (PRD FR-3, FR-5).

Bounded: at most ``MAX_ROUNDS`` retrieval rounds and ``MAX_LLM_CALLS`` LLM calls per question.
One optional rewrite call gives a standalone query and its FR/AR/EN translations (each one a
dense arm). A question that names a text ("décret exécutif n° 19-379") is searched in that text
first, with the texts that amend it; the articles it names ("art. 16") are fetched by metadata
and put first, with the amending articles that mention them. In a follow-up, the articles the
previous answer cited are fetched the same way and kept in every round. The answer
call sees whole articles; a ``NOT_FOUND`` after a filtered round earns one unfiltered round.
The verifier then drops the claims their passages do not state (one call). The model only
picks ``[S#]`` labels: ``render_legal`` writes the citations.
"""

import re
import time
from collections.abc import Sequence
from typing import Protocol

import structlog

from workbench.agent.budget import Budget
from workbench.agent.deps import AgentDeps, Generator
from workbench.agent.language import script_language
from workbench.agent.verify import verify_reply
from workbench.answer import LegalAnswer, cite, cited_labels, render_legal
from workbench.legal.models import (
    TYPE_CODES,
    AnswerRecord,
    Citation,
    Language,
    Passage,
    Task,
    Trace,
)
from workbench.llm.client import GenerationResult
from workbench.llm.prompts import build_qa_prompt
from workbench.llm.rewrite import QueryRewrite
from workbench.retrieval.passages import PassageFilter, PassageHit

log = structlog.get_logger(__name__)

MAX_ROUNDS = 3
MAX_LLM_CALLS = 5
MAX_CONTEXT_PASSAGES = 12  # whole articles can add parts beyond the top 8 hits
# Fused candidates the reranker left out, still shown (as is, after the reranked ones). On the
# full index (H4, dev split) every reranker miss was in the fused top 5: hit@5 0.93 vs 0.90.
RESCUED_FUSED = 5
MAX_RESCUED = 4
# Articles of the previous answer kept in a follow-up's context: an answer rarely cites more.
MAX_CARRIED_ARTICLES = 4

EMPTY_REASON: dict[Language, str] = {
    "fr": "La question est vide : il n'y a rien à rechercher.",
    "ar": "السؤال فارغ: لا يوجد ما يمكن البحث عنه.",
}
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


# An article named in the question: "article 16", "art. 5 bis", "article 1er", "articles 3 et 5",
# "المادة 16", "المادة 5 مكرر", "المادة الأولى".
_SUFFIX = r"(?:\s+(bis|ter|quater|مكرر))?"
_FR_ARTICLE_RE = re.compile(
    rf"\bart(?:icles?|s?\.|s?\b)\s*((?:\d{{1,4}}(?:\s*(?:er|ère))?{_SUFFIX}(?:\s*(?:,|et)\s*)?)+)",
    re.IGNORECASE,
)
_AR_ARTICLE_RE = re.compile(
    rf"(?:ال)?(?:مادة|مواد)\s*((?:(?:\d{{1,4}}|الأولى|الاولى){_SUFFIX}(?:\s*(?:،|,|و)\s*)?)+)"
)
_ONE_ARTICLE_RE = re.compile(rf"(\d{{1,4}}|الأولى|الاولى)(?:\s*(?:er|ère))?{_SUFFIX}", re.I)
_ARABIC_MARKS = re.compile("[\u064b-\u0652\u0640]")  # harakat, shadda, tatweel


def named_articles(question: str) -> tuple[str, ...]:
    """Article numbers a question names, as passages store them: ``"16"``, ``"5 bis"``.

    Like ``named_texts``, only a search filter: the citation still comes from the passage.
    """
    text = _ARABIC_MARKS.sub("", question.translate(_ARABIC_DIGITS))
    found: dict[str, None] = {}
    for pattern in (_FR_ARTICLE_RE, _AR_ARTICLE_RE):
        for group in pattern.finditer(text):
            for one in _ONE_ARTICLE_RE.finditer(group.group(1)):
                number = "1" if one.group(1) in ("الأولى", "الاولى") else str(int(one.group(1)))
                suffix = (one.group(2) or "").lower().replace("مكرر", "bis")
                found.setdefault(f"{number} {suffix}".strip())
    return tuple(found)


# One reference ``cite`` writes: "(Loi n° 23-12, art. 5 ; Décret exécutif n° 19-379, art. 3)".
_REFERENCE_RE = re.compile(r"\(([^()]+)\)")
_REFERENCE_SEPARATOR_RE = re.compile(r"\s[;؛]\s")


def cited_articles(answer: str) -> list[tuple[tuple[str, ...], str]]:
    """``(text_key candidates, article)`` of each "text, article" an answer's references name.

    Reads only the parentheses ``cite`` writes from passage metadata, in either language, so a
    follow-up can fetch what the previous answer cited. Like ``named_texts``, a search filter
    only: the follow-up's citations still come from the passages it fetches.
    """
    found: dict[tuple[tuple[str, ...], str], None] = {}
    for reference in _REFERENCE_RE.finditer(answer):
        for item in _REFERENCE_SEPARATOR_RE.split(reference.group(1)):
            keys = named_texts(item)
            articles = named_articles(item)
            if keys and len(articles) == 1:
                found.setdefault((keys, articles[0]))
    return list(found)


async def _carried(
    deps: AgentDeps, history: Sequence["_HistoryMessage"], language: Language
) -> list[Passage]:
    """The articles the last answer in ``history`` cited, every part, in its order.

    Fetched in the follow-up's language, else in the other edition.
    """
    answer = next(
        (m.content for m in reversed(history) if m.role == "assistant" and m.content.strip()),
        "",
    )
    passages: dict[str, Passage] = {}
    for keys, article in cited_articles(answer)[:MAX_CARRIED_ARTICLES]:
        for lang in (language, None):
            if found := await deps.retriever.lookup(keys, (article,), lang):
                for p in found:
                    passages.setdefault(p.passage_id, p)
                break
    return list(passages.values())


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


class _HistoryMessage(Protocol):
    role: str
    content: str


MAX_REWRITE_FACT_CHARS = 300


def with_facts(question: str, facts: Sequence[tuple[str, str]]) -> str:
    """The question with the user's answers appended, for the search rewrite only."""
    answers = "; ".join(f"{q.strip()} {a.strip()}" for q, a in facts if a.strip())
    if not answers:
        return question
    return f"{question} ({answers[:MAX_REWRITE_FACT_CHARS]})"


async def _rewrite(
    deps: AgentDeps,
    question: str,
    trace: Trace,
    budget: Budget,
    previous: str | None = None,
) -> QueryRewrite | None:
    if deps.rewriter is None:
        return None
    started = time.perf_counter()
    before = budget.used
    generator = deps.rewrite_generator or deps.generator
    outcome = await deps.rewriter.rewrite(_Counted(generator, budget), question, previous)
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

    def __init__(self, generator: Generator, budget: Budget) -> None:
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
    articles: tuple[str, ...] = (),
    carried: Sequence[Passage] = (),
    requested: Sequence[Passage] = (),
) -> list[Passage]:
    started = time.perf_counter()
    pinned: list[Passage] = []
    if where and articles:  # a named text and a named article: fetch it, don't search for it
        pinned = await _named_articles(deps, where.text_keys, articles, trace.language)
    fetched = len(pinned)
    named = {p.passage_id for p in pinned}
    asked = [p for p in requested if p.passage_id not in named]
    pinned += asked  # the request's own (a scenario tree leaf): what its questions relied on
    named |= {p.passage_id for p in asked}
    kept = [p for p in carried if p.passage_id not in named]
    pinned += kept  # what the previous answer cited: the follow-up is most likely about it
    fused = await deps.retriever.search(question, arms=arms, where=where)
    hits: list[PassageHit] = await deps.retriever.rerank(question, fused)
    seen = {p.passage_id for p in pinned}
    searched = [p for p in await deps.retriever.expand(hits) if p.passage_id not in seen]
    passages = (pinned + searched)[:MAX_CONTEXT_PASSAGES]
    shown = {p.passage_id for p in passages}
    rescued = [h.passage for h in fused[:RESCUED_FUSED] if h.passage.passage_id not in shown][
        :MAX_RESCUED
    ]
    passages += rescued
    scope = f" in {', '.join(where.text_keys)} and its amendments" if where else ""
    if fetched:
        scope += f", art. {', '.join(articles)} fetched"
    if asked:
        scope += f", {len(asked)} passage(s) from the request pinned"
    if kept:
        scope += f", {len(kept)} passage(s) of the previous answer kept"
    trace.add(
        "search",
        f"Search round {round_no}{scope}: {len(hits)} passages, {len(passages)} after expansion"
        + (f" ({len(rescued)} kept from before reranking)" if rescued else ""),
        detail={
            "query": question,
            "arms": [{"text": t, "language": lang} for t, lang in arms],
            "filter": list(where.text_keys) if where else [],
            "pinned": [p.passage_id for p in pinned],
            "hits": [{"id": h.passage.passage_id, "score": round(h.score, 4)} for h in hits],
            "rescued": [p.passage_id for p in rescued],
        },
        passages=[p.passage_id for p in passages],
        duration_ms=_ms(started),
    )
    return passages


# The new wording of an amended article opens with its quoted heading: « Art. 16. — …,
# “المادّة 16: … (digits may be Arabic-Indic).
_QUOTED_HEADING = re.compile(
    r"[«“\"]\s*(?:Art\.?|Article|المادّة|المادة)\s*([0-9\u0660-\u0669]{1,4}(?:\s*(?:bis|مكرر))?)",
    re.IGNORECASE,
)
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _headings(text: str) -> list[str]:
    return [
        re.sub(r"\s*(?:bis|مكرر)$", " bis", m.group(1).translate(_ARABIC_INDIC), flags=re.I)
        for m in _QUOTED_HEADING.finditer(text)
    ]


async def _rewritten(deps: AgentDeps, amending: Passage) -> set[str]:
    """The article numbers whose new wording this part of an amending article holds.

    A part continues the last heading of the parts before it, and holds every heading it
    contains. Without any quoted heading ("l'article 5 … est modifié : …"), the one article
    its text names, if it names exactly one.
    """
    parts = await deps.retriever.article(amending)
    carried: list[str] = []
    for part in parts:
        if part.part >= amending.part:
            break
        carried = _headings(part.text)[-1:] or carried
    own = _headings(amending.text)
    if own or carried:
        return set(carried + own)
    if any(_headings(part.text) for part in parts):
        return set()
    named = set(named_articles(amending.text)) - {amending.article}  # "Art. 3. — L'article 5 …"
    return named if len(named) == 1 else set()


async def with_amended_articles(
    deps: AgentDeps,
    question: str,
    rendered: LegalAnswer,
    passages: list[Passage],
    language: Language,
    twins: dict[str, Passage],
    *,
    rejected: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[Citation], list[str]]:
    """The answer's citations and passage IDs, plus the article its amending passages amend.

    An answer that gives a rule as amended often cites only the amending text ("Décret exécutif
    n° 21-196, art. 2") while the question is about the article it changes ("article 16 du
    décret 19-379"). That article is cited too when its original is in the context: the one
    the question names, else the best-ranked one the cited part rewrites. From metadata and
    the gazette's own headings, never from model text. An article in ``rejected`` (the answer
    cited it, the verifier dropped that claim) is not brought back.
    """
    by_id = {p.passage_id: p for p in passages}
    asked = set(named_articles(question))
    cited = list(rendered.passages)
    citations = list(rendered.citations)
    have = {(c.text, c.article) for c in citations}
    refused = {(by_id[r].text_key, by_id[r].article) for r in rejected if r in by_id}
    for passage_id in rendered.passages:
        amending = by_id.get(passage_id)
        if amending is None or not amending.amends:
            continue
        rewritten = await _rewritten(deps, amending)
        originals = [  # context order: best-ranked first
            o
            for o in passages
            if o.text_key in amending.amends
            and o.article in rewritten
            and o.passage_id != passage_id
            and (o.text_key, o.article) not in refused
        ]
        if asked & rewritten:
            originals = [o for o in originals if o.article in asked]
        if not originals:
            continue
        original = originals[0]
        if any(
            by_id[i].text_key == original.text_key and by_id[i].article == original.article
            for i in cited
            if i in by_id
        ):
            continue  # already cited, maybe in the other edition
        for citation in cite([original], language, twins)[1]:
            if (citation.text, citation.article) not in have:
                have.add((citation.text, citation.article))
                citations.append(citation)
        cited.append(original.passage_id)
    return citations, cited


async def _named_articles(
    deps: AgentDeps, text_keys: tuple[str, ...], articles: tuple[str, ...], language: Language
) -> list[Passage]:
    """The named articles, then the amending passages that mention one of them (newest first).

    The model then sees the rule and what changed it, and the prompt asks it to give the rule
    as amended and cite both. Falls back to the other edition when the question's has neither.
    """
    for lang in (language, None):
        original = await deps.retriever.lookup(text_keys, articles, lang)
        amending = [
            p
            for p in await deps.retriever.amendments(text_keys, lang)
            if set(named_articles(p.text)) & set(articles)
        ]
        if original or amending:
            return original + amending
    return []


# How a model may still refer to its context in a refusal, and what the user is told instead.
_CONTEXT_WORDS = {
    "fr": (
        re.compile(
            r"\b(?:les|ces)\s+(?:"
            r"(?:passages|extraits)(?:\s+(?:fournis|donnés|communiqués|transmis|ci-dessus))?"
            r"|(?:textes|sources|documents|articles)\s+"
            r"(?:fournis|fournies|donnés|données|communiqués|transmis|ci-dessus))\b",
            re.IGNORECASE,
        ),
        "les textes du Journal officiel de notre collection",
    ),
    "ar": (
        re.compile(
            r"(?:ال)?(?:نصوص|مقاطع|فقرات|مواد)\s+ال(?:مقدمة|مقدّمة|معطاة|مرفقة|متوفرة|متاحة)"
        ),
        "نصوص الجريدة الرسمية في مجموعتنا",
    ),
}
# Words that still give away the machinery after that substitution: the reason is not used.
_LEAKS = re.compile(
    r"\bpassages?\b|\bextraits?\b|\bS\d+\b|NOT_FOUND|\binstructions?\b|\bprompt\b|"
    r"\bcontexte\b|المقاطع|المقطع|التعليمات|السياق",
    re.IGNORECASE,
)
MAX_REASON_CHARS = 300


def refusal_reason(text: str, language: Language) -> str | None:
    """The model's one-sentence refusal, worded for the user, or None to use the fixed one.

    "Les passages fournis ne mentionnent pas X" becomes "Les textes du Journal officiel de notre
    collection ne mentionnent pas X". A reason still naming the machinery, too long, or in the
    other language is dropped.
    """
    pattern, replacement = _CONTEXT_WORDS[language]

    def replace(match: re.Match[str]) -> str:
        start = match.start() == 0 or text[: match.start()].rstrip().endswith((".", ":"))
        return replacement[0].upper() + replacement[1:] if start else replacement

    reason = pattern.sub(replace, text.strip())
    if not reason or len(reason) > MAX_REASON_CHARS or _LEAKS.search(reason):
        return None
    if script_language(reason) != language:
        return None
    return reason


async def answer_question(
    task: Task,
    trace: Trace,
    deps: AgentDeps,
    *,
    history: Sequence[_HistoryMessage] = (),
    facts: Sequence[tuple[str, str]] = (),
    pinned: Sequence[str] = (),
) -> AnswerRecord:
    """Answer one question task within the round and call budgets.

    ``facts``: (question, answer) pairs the user gave along a scenario tree path, shown to the
    model as their situation and added to the rewrite; never cited. ``pinned``: passage IDs
    the tree already relied on, kept first in every round."""
    question = " ".join(t for t in (task.question, task.instruction) if t)
    language = trace.language
    trace.model = deps.model
    if not any(ch.isalnum() for ch in task.question or ""):  # "   ", "?!": nothing to search
        trace.add("error", "Empty question: refused")
        trace.outcome = "refused"
        return AnswerRecord.refusal(task.id, EMPTY_REASON[language])
    budget = Budget(trace, MAX_LLM_CALLS)
    previous = next(
        (m.content.strip() for m in reversed(history) if m.role == "user" and m.content.strip()),
        None,
    )
    rewrite = await _rewrite(deps, with_facts(question, facts), trace, budget, previous=previous)
    arms = _arms(rewrite, question)
    keys = named_texts(" ".join([question, *(t for t, _ in arms)]))
    articles = named_articles(question)
    if not articles and history and rewrite is not None:
        articles = named_articles(rewrite.query)
    carried = await _carried(deps, history, language) if history else []
    requested = list((await deps.retriever.get(pinned)).values()) if pinned else []
    scopes: list[PassageFilter | None] = (
        [PassageFilter(text_keys=keys, amending=True)] if keys else []
    )
    scopes.append(None)

    reason = NOT_FOUND_REASON[language]
    for round_no, where in enumerate(scopes[:MAX_ROUNDS], start=1):
        passages = await _search(
            deps, question, arms, where, round_no, trace, articles, carried, requested
        )
        if not passages:
            continue  # nothing in that scope: widen without spending a call
        if budget.left <= 0:
            break
        twins = await deps.retriever.twins(passages)
        system, user = build_qa_prompt(question, language, passages, history=history, facts=facts)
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
            reason = refusal_reason(rendered.answer, language) or reason
            continue  # a filtered round may have been too narrow: widen
        if not rendered.citations:
            break  # an answer without a citable source is not given (FR-3)
        if deps.verify and budget.left > 0:
            rendered = await _verify(deps, result.text or "", passages, twins, trace, budget)
            if not rendered.citations:
                continue  # no cited claim held up: widen if a round is left, else refuse
        raw = {passages[n - 1].passage_id for n in cited_labels(result.text or "", len(passages))}
        citations, cited = await with_amended_articles(
            deps,
            question,
            rendered,
            passages,
            language,
            twins,
            rejected=raw - set(rendered.passages),
        )
        if len(cited) > len(rendered.passages):
            trace.add(
                "answer",
                f"Cite the amended article(s) too: {len(cited) - len(rendered.passages)} added",
                detail={"citations": [c.model_dump() for c in citations]},
                passages=cited[len(rendered.passages) :],
            )
        trace.outcome = "answered"
        return AnswerRecord(
            id=task.id,
            answer=rendered.answer,
            refused=False,
            citations=citations,
            passages=cited,
        )
    trace.outcome = "refused"
    return AnswerRecord.refusal(task.id, reason)


async def _verify(
    deps: AgentDeps,
    reply: str,
    passages: list[Passage],
    twins: dict[str, Passage],
    trace: Trace,
    budget: Budget,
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

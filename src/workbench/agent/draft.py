"""The drafting agent: plan -> retrieve -> requirements -> draft -> self-check -> revise ->
verify -> render (PRD FR-7).

About 6 LLM calls for at most ``MAX_LLM_CALLS``. The brief's facts are used and its gaps become
placeholders ("[NOM DE L'EMPLOYEUR]"), listed at the end as assumptions to complete. Each
obligation sentence of the draft carries ``[S#]`` labels that become "(texte, art.)" from
passage metadata. The self-check is the check agent's own step run on the draft (FR-6 steps
4-5); what it flags is fixed in one revision. The verifier then drops obligation sentences their
passages do not state.
"""

import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from workbench.agent.budget import Budget, json_object
from workbench.agent.check import (
    Refuse,
    Requirement,
    check_requirements,
    list_requirements,
    retrieve_with_governing,
    with_pinned,
)
from workbench.agent.deps import AgentDeps
from workbench.agent.document import split_clauses
from workbench.agent.draft_templates import (
    PLACEHOLDER_RULES,
    Template,
    choices,
    outline,
    pick,
    search_topics,
)
from workbench.agent.verify import verify_reply
from workbench.answer import cited_labels, render_legal, strip_labels
from workbench.config import get_settings
from workbench.legal.models import AnswerRecord, Language, Passage, Task, Trace
from workbench.llm.prompts import (
    NOTES_HEADING,
    build_brief_prompt,
    build_draft_prompt,
    build_revise_prompt,
    build_scope_prompt,
    facts_note,
)

MAX_LLM_CALLS = 15
MAX_QUERIES = 6
# The cap is the DRAFT_MAX_PASSAGES setting (default 24): the check's 32 cost drafts 3 of 34
# expected obligations (2026-12-11).
# The first search finds the text the document falls under, but only a few of its articles: the
# rest of the budget searches the same queries inside that text (dev briefs: 17 -> 22 of 34
# expected articles retrieved, 2026-12-11). Two texts instead of one: 20. Adding one query per
# template section to that second round: 20 -> 23 of 34 on the dry-run plans (2026-12-11).
FIRST_PASSAGES = 16
# A checklist rule per template section first, 16 at most: at the check agent's 12, a public
# procurement draft spent two on payment and two on disputes and had none left for termination,
# a section the draft then left "[Sans objet]" with its article retrieved (2026-12-11).
MAX_REQUIREMENTS = 16

TEXT: dict[Language, dict[str, str]] = {
    "fr": {
        "instruction": "Rédige ce document conformément au droit algérien.",
        "no_rules": "Les textes du Journal officiel de notre collection ne permettent pas de "
        "rédiger ce document avec des obligations sourcées.",
        "unavailable": "Le service de génération est indisponible : le document n'a pas pu "
        "être rédigé.",
        "assumptions": "Informations à compléter",
        "not_found": "Le document est introuvable.",
        "unreadable": "Le document n'a pas pu être lu.",
    },
    "ar": {
        "instruction": "حرر هذه الوثيقة وفقا للقانون الجزائري.",
        "no_rules": "لا تسمح نصوص الجريدة الرسمية في مجموعتنا بتحرير هذه الوثيقة بالتزامات "
        "موثقة المصدر.",
        "unavailable": "خدمة التوليد غير متاحة: تعذر تحرير الوثيقة.",
        "assumptions": "معلومات يجب استكمالها",
        "not_found": "الوثيقة غير موجودة.",
        "unreadable": "تعذرت قراءة الوثيقة.",
    },
}


class _HistoryMessage(Protocol):
    role: str
    content: str


async def draft_document(
    task: Task,
    trace: Trace,
    base_dir: Path | None,
    deps: AgentDeps,
    *,
    history: Sequence[_HistoryMessage] = (),
    facts: Sequence[tuple[str, str]] = (),
    pinned: Sequence[str] = (),
) -> AnswerRecord:
    """``facts``: (question, answer) pairs the user gave along a scenario tree path, merged
    with the brief's own (never listed as missing, never cited). ``pinned``: passage IDs the
    tree already relied on, put first among the rules."""
    trace.model = deps.model
    try:
        return await _draft(task, trace, deps, history=history, facts=facts, pinned=pinned)
    except Refuse as stop:
        trace.outcome = stop.outcome  # type: ignore[assignment]
        return AnswerRecord.refusal(task.id, TEXT[trace.language][stop.key])


async def _draft(
    task: Task,
    trace: Trace,
    deps: AgentDeps,
    *,
    history: Sequence[_HistoryMessage] = (),
    facts: Sequence[tuple[str, str]] = (),
    pinned: Sequence[str] = (),
) -> AnswerRecord:
    language = trace.language
    words = TEXT[language]
    prior_briefs = [m.content.strip() for m in history if m.role == "user" and m.content.strip()]
    brief = (
        "\n\n".join([*prior_briefs[-3:], task.brief or ""]).strip()
        if prior_briefs
        else (task.brief or "")
    )
    instruction = task.instruction or words["instruction"]
    budget = Budget(trace, MAX_LLM_CALLS)
    searched = brief  # the brief's own words search; the facts only inform the prompts
    if note := facts_note(facts):
        brief = f"{brief}\n\n{note}".strip()

    doc_type, template, missing, queries = await _plan(deps, budget, brief, instruction)
    missing = [m for m in missing if not _answered(m, facts)]
    topics = search_topics(template, language)
    sections = [f"{s} {template.name[language]}" for s in template.sections[language]]

    async def scope(found: list[Passage]) -> list[Passage]:
        return await _in_scope(deps, budget, brief, instruction, doc_type, found, trace)

    passages = await _rules(
        deps, [searched.strip() or instruction, *queries, *topics], sections, trace, scope
    )
    passages = await with_pinned(deps, pinned, passages, get_settings().draft_max_passages, trace)
    if not passages:
        raise Refuse("no_rules")
    twins = await deps.retriever.twins(passages)
    requirements = await list_requirements(
        deps,
        budget,
        f"{brief}\n\n{instruction}",
        doc_type,
        language,
        passages,
        trace,
        sections=template.sections[language],
        limit=MAX_REQUIREMENTS,
    )
    draft = await _write(
        deps,
        budget,
        brief,
        instruction,
        doc_type,
        template,
        language,
        missing,
        requirements,
        passages,
        trace,
    )
    draft, notes = split_notes(draft, NOTES_HEADING[language])
    draft = await _self_check(
        deps, budget, instruction, doc_type, language, requirements, passages, draft, trace
    )
    if notes:  # checked by the verifier and rendered, but never by the self-check
        draft += f"\n\n**{NOTES_HEADING[language]}**\n" + "\n".join(notes)
    if deps.verify and budget.left > 0:
        draft = await _verify(deps, budget, draft, passages, trace)
        body, notes = split_notes(draft, NOTES_HEADING[language])
        # A note is only worth showing with its sourced rule: drop the bullets whose labelled
        # sentence the verifier removed, and the heading when none is left.
        kept = [n for n in notes if _LABEL.search(n)]
        if kept != notes:
            draft = body + (
                f"\n\n**{NOTES_HEADING[language]}**\n" + "\n".join(kept) if kept else ""
            )

    rendered = render_legal(draft, passages, language, twins, placeholders=True)
    if not rendered.citations:
        raise Refuse("no_rules")
    document, notes = split_notes(rendered.answer, NOTES_HEADING[language])
    document = _CLOSING_RULES.sub("", document)  # the model's "---", "***", lone "*": ours follow
    notes = [n for n in notes if not _RULE_LINE.fullmatch(n)]
    answer = document
    if notes:
        answer += f"\n\n**{NOTES_HEADING[language]}**\n" + "\n".join(notes)
    if missing:
        answer += f"\n\n---\n\n**{words['assumptions']}**\n" + "\n".join(f"- {m}" for m in missing)
    trace.add(
        "answer",
        f"Draft ready: {len(rendered.citations)} article(s) cited, {len(notes)} note(s), "
        f"{len(missing)} fact(s) to complete",
        detail={
            "doc_type": doc_type,
            "document": document,
            "notes": [n.lstrip("-*• ").strip() for n in notes],
            "missing": missing,
            "placeholders": list(dict.fromkeys(_PLACEHOLDER.findall(document))),
            "citations": [c.model_dump() for c in rendered.citations],
        },
        passages=rendered.passages,
    )
    trace.outcome = "answered"
    return AnswerRecord(
        id=task.id,
        answer=answer,
        refused=False,
        citations=rendered.citations,
        passages=rendered.passages,
    )


_LABEL = re.compile(r"\[S\d+")
_CLOSING_RULES = re.compile(r"(?:\s*\n[-*_ ]+)+$")
_RULE_LINE = re.compile(r"[-*_ ]+")
_PLACEHOLDER = re.compile(r"\[[^\[\]\n]{2,80}\]")


async def _rules(
    deps: AgentDeps,
    queries: list[str],
    sections: list[str],
    trace: Trace,
    scope: Callable[[list[Passage]], Awaitable[list[Passage]]] | None = None,
) -> list[Passage]:
    """The brief's own words and the planned queries, then the same queries and one per
    template section ("Modalités de paiement marché public") inside the governing text. The
    brief, not the instruction, searches: it names the parties' status and the facts
    ("domicilie son activité à son lieu de résidence"), the instruction only the task
    ("Rédige ce document…")."""
    cap = get_settings().draft_max_passages
    return await retrieve_with_governing(
        deps, queries, trace, FIRST_PASSAGES, cap, within_only=sections, scope=scope
    )


async def _in_scope(
    deps: AgentDeps,
    budget: Budget,
    brief: str,
    instruction: str,
    doc_type: str,
    passages: list[Passage],
    trace: Trace,
) -> list[Passage]:
    """The passages whose text can govern this document, judged by the texts' titles. Search
    takes the closest wording: with no general rule on fixed-term contracts in the collection
    (Loi 90-11 is from 1990), a brief hiring an accountant found the decree for doctorate
    holders hired for research, and the draft became a research contract (issue #112). One
    call; when it fails, every passage is kept."""
    started = time.perf_counter()
    titles: dict[str, str] = {}
    for p in passages:
        titles.setdefault(p.text_key, p.text_title)
    system, user = build_scope_prompt(brief, instruction, doc_type, list(titles.items()))
    result = await budget.call(deps.generator, system, user)
    data = json_object(result.text) if result.ok else None
    excluded: dict[str, str] = {}
    for item in (data or {}).get("exclude") or []:
        key = item.get("key") if isinstance(item, dict) else item
        if isinstance(key, str) and key.strip() in titles:
            reason = item.get("reason") if isinstance(item, dict) else ""
            excluded[key.strip()] = str(reason or "").strip()[:200]
    kept = [p for p in passages if p.text_key not in excluded]
    trace.add(
        "plan",
        f"Scope: {len(titles) - len(excluded)} of {len(titles)} text(s) kept, "
        f"{len(passages) - len(kept)} passage(s) left out"
        + ("" if data else f" (failed: {result.error or 'invalid reply'})"),
        detail={
            "excluded": [{"text_key": k, "reason": r} for k, r in excluded.items()],
            "error": None if data else (result.error or "invalid_reply"),
        },
        passages=[p.passage_id for p in kept],
        llm_calls=result.usage.llm_calls,
        duration_ms=_ms(started),
    )
    return kept


def _answered(missing: str, facts: Sequence[tuple[str, str]]) -> bool:
    """Whether a fact the plan lists as missing is one the user already answered: its words
    are all in an answered question, or the other way round ("salaire" / "Quel salaire ?")."""
    want = _words(missing)
    for question, answer in facts:
        asked = _words(question)
        if answer.strip() and want and asked and (want <= asked or asked <= want):
            return True
    return False


_WORD = re.compile(r"\w{3,}")


def _words(text: str) -> set[str]:
    return {w.casefold() for w in _WORD.findall(text)}


def split_notes(draft: str, heading: str) -> tuple[str, list[str]]:
    """The document, and the lines of its closing notes section (what the brief asked for and
    the law does not allow), found by its heading in any Markdown form."""
    lines = draft.splitlines()
    want = heading.casefold()
    for i, line in enumerate(lines):
        if line.strip().strip("#*_: ").casefold() == want:
            notes = [n.strip() for n in lines[i + 1 :] if n.strip()]
            return "\n".join(lines[:i]).rstrip(), notes
    return draft, []


def _strings(value: object, limit: int, size: int = 300) -> list[str]:
    items = value if isinstance(value, list) else []
    out: list[str] = []
    for item in items:
        text = item.get("text") if isinstance(item, dict) else item
        if isinstance(text, str) and text.strip() and text.strip() not in out:
            out.append(text.strip()[:size])
    return out[:limit]


@dataclass(frozen=True)
class BriefPlan:
    """What the plan step reads in a brief (FR-7 step 1). ``error`` is set when the call failed
    or its reply was not a JSON object: every other field is then empty."""

    doc_type: str
    template: Template
    parties: list[str]
    facts: list[str]
    missing: list[str]
    queries: list[str]
    error: str | None = None


async def plan_brief(brief: str, instruction: str, deps: AgentDeps, budget: Budget) -> BriefPlan:
    """Document type, its template, the parties, the facts the brief gives and those it lacks,
    and search queries: one LLM call, added to the trace as a ``plan`` step. The draft pipeline
    starts with it; the scenario tree's interview calls it alone, to ask for the ``missing``
    facts."""
    trace = budget.trace
    started = time.perf_counter()
    system, user = build_brief_prompt(
        brief, instruction, language=trace.language, templates=choices()
    )
    result = await budget.call(deps.generator, system, user)
    data = json_object(result.text) if result.ok else None
    doc_type = str((data or {}).get("doc_type") or "").strip()[:120]
    plan = BriefPlan(
        doc_type=doc_type,
        template=pick((data or {}).get("template"), doc_type, brief),
        parties=_strings((data or {}).get("parties"), 10, 100),
        facts=_strings((data or {}).get("facts"), 20, 200),
        missing=_strings((data or {}).get("missing"), 15, 200),
        queries=_strings((data or {}).get("queries"), MAX_QUERIES),
        error=None if data else (result.error or "invalid_reply"),
    )
    trace.add(
        "plan",
        f"Plan: {doc_type or 'unknown type'} ({plan.template.key}), "
        f"{len(plan.missing)} missing fact(s), {len(plan.queries)} search queries"
        + ("" if data else f" (failed: {result.error or 'invalid reply'})"),
        detail={
            "doc_type": doc_type,
            "parties": plan.parties,
            "facts": plan.facts,
            "missing": plan.missing,
            "queries": plan.queries,
            "error": plan.error,
        },
        llm_calls=result.usage.llm_calls,
        duration_ms=_ms(started),
    )
    return plan


async def _plan(
    deps: AgentDeps, budget: Budget, brief: str, instruction: str
) -> tuple[str, Template, list[str], list[str]]:
    """``plan_brief``, refused when no provider could answer."""
    plan = await plan_brief(brief, instruction, deps, budget)
    if plan.error in ("not_configured", "providers_exhausted"):
        raise Refuse("unavailable", "fallback")
    return plan.doc_type, plan.template, plan.missing, plan.queries


async def _write(
    deps: AgentDeps,
    budget: Budget,
    brief: str,
    instruction: str,
    doc_type: str,
    template: Template,
    language: Language,
    missing: list[str],
    requirements: list[Requirement],
    passages: list[Passage],
    trace: Trace,
) -> str:
    started = time.perf_counter()
    system, user = build_draft_prompt(
        brief,
        instruction,
        doc_type,
        language,
        missing,
        [(r.id, r.text, r.labels) for r in requirements],
        passages,
        outline=outline(template, language),
        placeholders=PLACEHOLDER_RULES[language],
    )
    result = await budget.call(deps.generator, system, user)
    draft = (result.text or "").strip() if result.ok else ""
    labels = cited_labels(draft, len(passages))
    trace.add(
        "draft",
        f"Draft: {len(draft)} chars, {len(labels)} passage(s) cited"
        if draft
        else f"Draft failed: {result.error or 'empty reply'}",
        detail={"chars": len(draft), "labels": labels, "error": result.error},
        llm_calls=result.usage.llm_calls,
        duration_ms=_ms(started),
    )
    if not draft:
        raise Refuse("unavailable", "fallback")
    return draft


async def _self_check(
    deps: AgentDeps,
    budget: Budget,
    instruction: str,
    doc_type: str,
    language: Language,
    requirements: list[Requirement],
    passages: list[Passage],
    draft: str,
    trace: Trace,
) -> str:
    """Check the draft against the checklist (FR-6 steps 4-5) and fix it once."""
    if budget.left <= 2:  # keep calls for the revision and the verifier
        return draft
    clauses, _ = split_clauses([(None, strip_labels(draft))])
    findings = await check_requirements(
        deps, budget, instruction, doc_type, language, requirements, clauses, trace
    )
    flagged = [f for f in findings if f.status in ("contradicted", "missing")]
    problems = [(f.issue or f.requirement.text, f.fix) for f in flagged]
    # A rule never gets cited when the self-check leaves it out of its reply (1-3 of 16 on the
    # dev briefs), or when the draft applies it without its label (judged satisfied, since the
    # self-check reads the draft without labels). The first kind always goes to the revision;
    # the second only rides along with one that runs anyway, so a clean draft costs no call.
    verdicts = {f.requirement.id: f.status for f in findings}
    problems += uncited_problems(requirements, draft, len(passages), lambda r: r.id not in verdicts)
    if problems:
        problems += uncited_problems(
            requirements, draft, len(passages), lambda r: verdicts.get(r.id) == "satisfied"
        )
    if not problems or budget.left <= 1:
        return draft
    started = time.perf_counter()
    system, user = build_revise_prompt(draft, problems, language, passages)
    result = await budget.call(deps.generator, system, user)
    revised = (result.text or "").strip() if result.ok else ""
    keep = bool(revised) and bool(cited_labels(revised, len(passages)))
    trace.add(
        "draft",
        f"Revise: {len(problems)} problem(s) fixed"
        if keep
        else f"Revise failed ({result.error or 'no labels left'}): first draft kept",
        detail={"problems": [issue for issue, _ in problems], "error": result.error},
        llm_calls=result.usage.llm_calls,
        duration_ms=_ms(started),
    )
    return revised if keep else draft


def uncited_problems(
    requirements: Sequence[Requirement],
    draft: str,
    count: int,
    include: Callable[[Requirement], bool],
) -> list[tuple[str, str]]:
    """A revision problem for each checklist rule ``include`` picks whose passages the draft
    cites none of. A party's duty is never one: it is not a clause to add (the self-check's
    "missing" verdict on a duty is dropped on purpose)."""
    cited = set(cited_labels(draft, count))
    problems = []
    for r in requirements:
        if not include(r) or r.kind == "duty" or not r.labels or cited & set(r.labels):
            continue
        labels = ", ".join(f"[S{n}]" for n in r.labels)
        problems.append(
            (
                f"Rule not cited in the draft: {r.text}",
                f"If it applies to this document, apply it where it belongs and end that "
                f"sentence with {labels}. If a sentence already applies it, add {labels} to it.",
            )
        )
    return problems


async def _verify(
    deps: AgentDeps, budget: Budget, draft: str, passages: list[Passage], trace: Trace
) -> str:
    started = time.perf_counter()
    checked = await verify_reply(
        draft,
        passages,
        lambda system, user: budget.call(deps.generator, system, user),
        drafting=True,
    )
    trace.add(
        "verify",
        f"Verify: skipped ({checked.error}), draft kept"
        if checked.error
        else f"Verify: dropped {len(checked.dropped)} of {checked.checked} sourced sentence(s)",
        detail={"checked": checked.checked, "dropped": checked.dropped, "error": checked.error},
        llm_calls=checked.usage.llm_calls,
        duration_ms=_ms(started),
    )
    return checked.reply


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)

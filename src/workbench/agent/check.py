"""The document check agent: read -> classify -> retrieve -> requirements -> check -> verify
-> render (PRD FR-6).

Plain Python, one LLM call per step (two for a long checklist), about 5 calls in all for at
most ``MAX_LLM_CALLS``. Every requirement cites ``[S#]`` passages; findings are written from
the requirement's passages' metadata (``answer.cite``), never from model-typed articles. Quotes
are checked against the document. The verifier drops findings whose passages do not state the
requirement. Every step goes to the trace.
"""

import time
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import structlog

from workbench.agent.budget import Budget, json_object
from workbench.agent.deps import AgentDeps
from workbench.agent.document import Clause, find_quote, read_document, split_clauses
from workbench.agent.language import script_language
from workbench.agent.verify import verify_claims
from workbench.answer import cite, cited_labels
from workbench.config import get_settings
from workbench.legal.models import AnswerRecord, Citation, Language, Passage, Task, Trace
from workbench.llm.prompts import (
    build_check_prompt,
    build_classify_prompt,
    build_requirements_prompt,
    facts_note,
)
from workbench.retrieval.passages import PassageFilter, PassageHit

log = structlog.get_logger(__name__)

MAX_LLM_CALLS = 15  # PRD FR-6
MAX_QUERIES = 6
PER_QUERY_TOP_N = 5
# 16 left the rule of a clause worded unlike the law out; ~15 queries (6 planned + 1 per clause)
# into 24 kept each query's top 1-2 only. 32 on P4's 8 test documents (2026-12-11): defects
# cited 21/28 and 20/28 at 24 -> 23/28, loi-23-12 art. 76 found. Drafts keep 24 (13 vs 16/34).
# The cap is the CHECK_MAX_PASSAGES setting (default 32).
# A second round inside the governing text (as drafts do) retrieved more planted defects on
# fixed queries (15/19 -> 18 at 20 + 12) but not end to end on P4's 8 documents (23/29 strict
# either way, 2026-12-11): the smaller first round lost a second text's article. So the first
# round keeps its 32 and the governing round adds up to 8 more: a short article of the
# governing text that no query ranks high (dex-25-170 art. 7, loi-22-18 art. 15) gets in.
# That round keeps the hybrid order: reranking its ~15 queries again doubled the search time
# (CPU cross-encoder), and inside one text the fused order ranked the short articles higher.
# Replayed on the dev documents' queries: 25/29 defect articles retrieved -> 27/29 reranked,
# 28/29 not; 28 + 8 lost loi-23-12 art. 75 again. Drafts keep the rerank (27/34 without, 29).
CHECK_GOVERNING_PASSAGES = 8
# Drafts' second round, inside the governing text: 3 left a short text's one-line articles out
# (dex-25-170 art. 7 and 13 rank 4th-5th for their query); a hit of rank 4-5 only comes after
# every query's top 3, so a large text's round is unchanged.
GOVERNING_TOP_N = 5
MAX_CLAUSE_QUERIES = 8  # each clause also searches by its own text, which bridges wording
CLAUSE_QUERY_CHARS = 300
MAX_PARTS_PER_HIT = 3  # a hit in a long annex brings its neighbours, not the whole annex
MAX_REQUIREMENTS = 12
CHECK_BATCH = 4  # requirements per check call: 4 findings per reply, well under the output cap

Status = str  # "satisfied" | "contradicted" | "missing"
# The prompt also allows "not_applicable": such verdicts are dropped (neither a finding nor a
# compliant point), like any status not listed here.
_STATUSES = ("satisfied", "contradicted", "missing")

TEXT: dict[Language, dict[str, str]] = {
    "fr": {
        "instruction": "Vérifie la conformité de ce document au droit algérien.",
        "not_found": "Le document est introuvable : la vérification n'a pas pu être faite.",
        "unreadable": "Le document n'a pas pu être lu : la vérification n'a pas pu être faite.",
        "no_rules": "Les textes du Journal officiel de notre collection ne permettent pas de "
        "vérifier ce document.",
        "unavailable": "Le service de génération est indisponible : le document n'a pas pu "
        "être vérifié.",
        "header": "Document analysé : {doc_type}. {count} constat(s) au regard des textes "
        "consultés.",
        "clean": "Document analysé : {doc_type}. Aucun manquement ni non-conformité relevé au "
        "regard des textes consultés.",
        "missing": "MANQUANT",
        "contradicted": "NON CONFORME",
        "clause": "Clause {id}{page} : « {quote} »",
        "page": " (p. {page})",
        "fix": "Correction proposée : {fix}",
        "satisfied": "Points conformes :",
        "cut": "Seul le début du document a été vérifié (document trop long).",
    },
    "ar": {
        "instruction": "تحقق من مطابقة هذه الوثيقة للقانون الجزائري.",
        "not_found": "الوثيقة غير موجودة: تعذر التحقق منها.",
        "unreadable": "تعذرت قراءة الوثيقة: تعذر التحقق منها.",
        "no_rules": "لا تسمح نصوص الجريدة الرسمية في مجموعتنا بالتحقق من هذه الوثيقة.",
        "unavailable": "خدمة التوليد غير متاحة: تعذر التحقق من الوثيقة.",
        "header": "الوثيقة المحللة: {doc_type}. عدد الملاحظات: {count}، استنادا إلى النصوص "
        "المعتمدة.",
        "clean": "الوثيقة المحللة: {doc_type}. لم يتم رصد أي نقص أو عدم مطابقة استنادا إلى "
        "النصوص المعتمدة.",
        "missing": "ناقص",
        "contradicted": "غير مطابق",
        "clause": "البند {id}{page}: «{quote}»",
        "page": " (ص {page})",
        "fix": "التصحيح المقترح: {fix}",
        "satisfied": "النقاط المطابقة:",
        "cut": "تم التحقق من بداية الوثيقة فقط (الوثيقة طويلة جدا).",
    },
}


@dataclass(frozen=True)
class Requirement:
    id: int
    text: str
    labels: tuple[int, ...]  # [S#] of the passages that state it
    kind: str = "content"  # "duty": a party's act outside the document, never a missing clause


@dataclass(frozen=True)
class Finding:
    requirement: Requirement
    status: Status
    clause: Clause | None
    quote: str
    issue: str
    fix: str


class Refuse(Exception):
    """Stop the check with a refusal: ``key`` names the reason in ``TEXT``."""

    def __init__(self, key: str, outcome: str = "refused") -> None:
        super().__init__(key)
        self.key = key
        self.outcome = outcome


async def check_document(
    task: Task,
    trace: Trace,
    base_dir: Path | None,
    deps: AgentDeps,
    *,
    facts: Sequence[tuple[str, str]] = (),
    pinned: Sequence[str] = (),
) -> AnswerRecord:
    """``facts``: (question, answer) pairs the user gave along a scenario tree path, added to
    the instruction the prompts see; never cited. ``pinned``: passage IDs the tree already
    relied on, put first among the rules."""
    trace.model = deps.model
    try:
        return await _check(task, trace, base_dir, deps, facts=facts, pinned=pinned)
    except Refuse as stop:
        trace.outcome = stop.outcome  # type: ignore[assignment]
        return AnswerRecord.refusal(task.id, TEXT[trace.language][stop.key])


async def _check(
    task: Task,
    trace: Trace,
    base_dir: Path | None,
    deps: AgentDeps,
    *,
    facts: Sequence[tuple[str, str]] = (),
    pinned: Sequence[str] = (),
) -> AnswerRecord:
    budget = Budget(trace, MAX_LLM_CALLS)
    clauses, cut = await _read(task, base_dir, deps, trace)
    if not any(ch.isalpha() for ch in task.instruction or ""):  # answer in the document's language
        trace.language = script_language(" ".join(c.text for c in clauses))
    language = trace.language
    words = TEXT[language]
    asked = task.instruction or words["instruction"]
    instruction = "\n\n".join(t for t in (asked, facts_note(facts)) if t)
    doc_type, queries = await _classify(deps, budget, instruction, clauses, trace)
    cap = get_settings().check_max_passages
    total = cap + CHECK_GOVERNING_PASSAGES
    passages = await retrieve_with_governing(
        deps,
        [asked, *queries, *_clause_queries(clauses)],
        trace,
        cap,
        total,
        rerank=False,
    )
    passages = await with_pinned(deps, pinned, passages, total, trace)
    if not passages:
        raise Refuse("no_rules")
    twins = await deps.retriever.twins(passages)
    requirements = await list_requirements(
        deps, budget, instruction, doc_type, language, passages, trace, clauses
    )
    findings = await check_requirements(
        deps, budget, instruction, doc_type, language, requirements, clauses, trace
    )
    findings = _merge_repeats(await _verify(deps, budget, findings, passages, trace), passages)

    flagged = [f for f in findings if f.status != "satisfied"]
    satisfied = [f for f in findings if f.status == "satisfied"]
    if not flagged and not satisfied:
        # The model judged every rule but none applies: our texts can't check this document.
        # Only a check that never got a reply means the service is down.
        judged = any(s.kind == "check" and not s.detail.get("error") for s in trace.steps)
        raise Refuse("no_rules") if judged else Refuse("unavailable", "fallback")
    lines = [
        (words["header"] if flagged else words["clean"]).format(
            doc_type=doc_type or "—", count=len(flagged)
        )
    ]
    if cut:
        lines.append(words["cut"])
    used: dict[str, Passage] = {}
    citations: dict[tuple[str, str], Citation] = {}

    report: list[dict] = []  # the findings as shown, for the UI (the "answer" step)

    def reference(requirement: Requirement) -> str:
        cited = [passages[n - 1] for n in requirement.labels]
        ref, found = cite(cited, language, twins)
        for passage in cited:
            used.setdefault(passage.passage_id, passage)
        for citation in found:
            citations.setdefault((citation.text, citation.article), citation)
        return ref

    def shown(finding: Finding) -> None:
        clause = finding.clause
        cited = [passages[n - 1] for n in finding.requirement.labels]
        report.append(
            {
                "requirement": finding.requirement.id,
                "status": finding.status,
                "rule": finding.requirement.text,
                "issue": finding.issue,
                "fix": finding.fix,
                "clause": {"id": clause.id, "title": clause.title, "page": clause.page}
                if clause
                else None,
                "quote": finding.quote,
                "citations": [c.model_dump() for c in cite(cited, language, twins)[1]],
                "passages": [p.passage_id for p in cited],
            }
        )

    for number, finding in enumerate(flagged, start=1):
        lines.append("")
        issue = finding.issue or finding.requirement.text
        lines.append(
            f"{number}. [{words[finding.status]}] {issue} {reference(finding.requirement)}"
        )
        if finding.clause and finding.quote:
            page = words["page"].format(page=finding.clause.page) if finding.clause.page else ""
            lines.append(
                "   " + words["clause"].format(id=finding.clause.id, page=page, quote=finding.quote)
            )
        if finding.fix:
            lines.append("   " + words["fix"].format(fix=finding.fix))
        shown(finding)
    if satisfied:
        lines += ["", words["satisfied"]]
        lines += [f"- {f.requirement.text} {reference(f.requirement)}" for f in satisfied]
        for finding in satisfied:
            shown(finding)

    trace.add(
        "answer",
        f"Report: {len(flagged)} issue(s), {len(satisfied)} requirement(s) met",
        detail={"doc_type": doc_type, "cut": cut, "findings": report},
        passages=list(used),
    )
    trace.outcome = "answered"
    return AnswerRecord(
        id=task.id,
        answer="\n".join(lines).strip(),
        refused=False,
        citations=list(citations.values()),
        passages=list(used),
    )


async def _read(
    task: Task, base_dir: Path | None, deps: AgentDeps, trace: Trace
) -> tuple[list[Clause], bool]:
    started = time.perf_counter()
    candidates = [(base_dir or Path.cwd()) / (task.document or "")]
    if base_dir is not None:  # else a path given from where ./run was started
        candidates.append(Path.cwd() / (task.document or ""))
    path = next((c for c in candidates if c.is_file()), candidates[0])
    if not path.is_file():
        trace.add("error", f"Document not found: {task.document}")
        raise Refuse("not_found")
    try:
        pages = await (deps.read_document or read_document)(path)
    except Exception as exc:  # unreadable, encrypted, OCR missing: refuse, never crash
        log.warning("check.read_failed", task_id=task.id, error=type(exc).__name__)
        trace.add("error", f"Document unreadable: {type(exc).__name__}")
        raise Refuse("unreadable") from exc
    clauses, cut = split_clauses(pages)
    if not clauses:
        trace.add("error", "Document has no readable text")
        raise Refuse("unreadable")
    trace.add(
        "read",
        f"Read {path.name}: {len(clauses)} clause(s)" + (" (cut: too long)" if cut else ""),
        detail={
            "file": task.document,
            "clauses": [{"id": c.id, "title": c.title, "page": c.page} for c in clauses],
            "cut": cut,
        },
        duration_ms=_ms(started),
    )
    return clauses, cut


async def _classify(
    deps: AgentDeps, budget: Budget, instruction: str, clauses: list[Clause], trace: Trace
) -> tuple[str, list[str]]:
    started = time.perf_counter()
    system, user = build_classify_prompt(
        instruction, [(c.id, c.title, c.text) for c in clauses], language=trace.language
    )
    result = await budget.call(deps.generator, system, user)
    data = json_object(result.text) if result.ok else None
    doc_type = str((data or {}).get("doc_type") or "").strip()[:120]
    queries: list[str] = []
    for item in (data or {}).get("queries") or []:
        text = item.get("text") if isinstance(item, dict) else item
        if isinstance(text, str) and text.strip() and text.strip() not in queries:
            queries.append(text.strip()[:300])
    queries = queries[:MAX_QUERIES]
    trace.add(
        "plan",
        f"Classify: {doc_type or 'unknown type'}, {len(queries)} search queries"
        + ("" if data else f" (failed: {result.error or 'invalid reply'})"),
        detail={
            "doc_type": doc_type,
            "domain": (data or {}).get("domain"),
            "queries": queries,
            "error": None if data else (result.error or "invalid_reply"),
        },
        llm_calls=result.usage.llm_calls,
        duration_ms=_ms(started),
    )
    if not result.ok and result.error in ("not_configured", "providers_exhausted"):
        raise Refuse("unavailable", "fallback")
    return doc_type, queries


async def retrieve_rules(
    deps: AgentDeps,
    queries: list[str],
    trace: Trace,
    limit: int | None = None,
    *,
    within: tuple[str, ...] = (),
    have: list[Passage] | None = None,
    top_n: int = PER_QUERY_TOP_N,
    rerank: bool = True,
) -> list[Passage]:
    """The rules for a document or a brief: the hits of every query, taken in turns.

    ``queries[0]`` is the user's instruction or the brief, often generic ("Vérifie la
    conformité de ce contrat"): it searches last, so the planned queries come first. Hits are
    taken one per query in turn, and each brings at most ``MAX_PARTS_PER_HIT`` parts of its
    article (the hit and its neighbours), so no single query or long annex fills the context.
    ``within`` restricts the search to those texts and the texts amending them. Passages in
    ``have`` are not taken again, and only the new ones are returned. ``rerank=False`` keeps
    the hybrid search's order: no cross-encoder call (seconds per query on a CPU).
    """
    if limit is None:
        limit = get_settings().check_max_passages
    started = time.perf_counter()
    ordered = [*queries[1:], *queries[:1]] if len(queries) > 1 else list(queries)
    scope = {"where": PassageFilter(text_keys=within, amending=True)} if within else {}
    if rerank:
        per_query = [await deps.retriever.retrieve(q, top_n=top_n, **scope) for q in ordered]
    else:
        per_query = [(await deps.retriever.search(q, **scope))[:top_n] for q in ordered]
    hits: dict[str, PassageHit] = {}
    for rank in range(top_n):
        for found in per_query:
            if rank < len(found):
                hits.setdefault(found[rank].passage.passage_id, found[rank])
    # Articles first: an annex or preamble part can't be cited (no article), and a long annex
    # (a model cahier des charges) otherwise fills the context and leaves nothing to cite
    ordered_hits = sorted(hits.values(), key=lambda h: h.passage.article is None)
    passages: list[Passage] = []
    seen = {p.passage_id for p in have or []}
    for hit in ordered_hits:
        if len(passages) >= limit:
            break
        for part in _around(await deps.retriever.article(hit.passage), hit.passage):
            if part.passage_id not in seen and len(passages) < limit:
                seen.add(part.passage_id)
                passages.append(part)
    detail: dict = {"queries": ordered, "hits": list(hits)}
    if within:
        detail["filter"] = list(within)
    trace.add(
        "search",
        f"Search {'in ' + ', '.join(within) if within else 'the rules'}: {len(queries)} queries, "
        f"{len(passages)} passages",
        detail=detail,
        passages=[p.passage_id for p in passages],
        duration_ms=_ms(started),
    )
    return passages


async def retrieve_with_governing(
    deps: AgentDeps,
    queries: list[str],
    trace: Trace,
    first: int,
    limit: int,
    *,
    within_only: Sequence[str] = (),
    scope: Callable[[list[Passage]], Awaitable[list[Passage]]] | None = None,
    rerank: bool = True,
) -> list[Passage]:
    """``first`` passages from every query, then the rest of ``limit`` from the same queries
    inside the text most of the citable ones come from (its amending texts included): the
    general queries find the governing text, its other articles hold the rules they missed.
    ``within_only`` queries search that second round only, after the others. ``scope`` keeps
    the first round's passages whose text applies, before the governing text is picked.
    ``rerank`` is the second round's (see ``retrieve_rules``). One ``search`` step per round."""
    passages = await retrieve_rules(deps, queries, trace, limit=min(first, limit))
    dropped: set[str] = set()
    if scope is not None and passages:
        found = passages
        passages = await scope(found)
        dropped = {p.text_key for p in found} - {p.text_key for p in passages}
    counts = Counter(p.text_key for p in passages if p.article)
    if not counts or len(passages) >= limit:
        return passages
    governing = counts.most_common(1)[0][0]
    more = await retrieve_rules(
        deps,
        [*queries, *within_only],
        trace,
        limit=limit - len(passages),
        within=(governing,),
        have=passages,
        top_n=GOVERNING_TOP_N,
        rerank=rerank,
    )
    return passages + [p for p in more if p.text_key not in dropped]


async def with_pinned(
    deps: AgentDeps, pinned: Sequence[str], passages: list[Passage], limit: int, trace: Trace
) -> list[Passage]:
    """The request's passages (a scenario tree leaf: what its questions relied on) first, then
    the search's, ``limit`` in all. IDs not in the index are left out. Without any, the
    passages and the trace are unchanged."""
    if not pinned:
        return passages
    found = list((await deps.retriever.get(pinned)).values())[:limit]
    ids = {p.passage_id for p in found}
    merged = (found + [p for p in passages if p.passage_id not in ids])[:limit]
    trace.add(
        "search",
        f"Pinned {len(found)} passage(s) from the request",
        detail={"pinned": [p.passage_id for p in found]},
        passages=[p.passage_id for p in merged],
    )
    return merged


def _clause_queries(clauses: list[Clause]) -> list[str]:
    """The text of the clauses that state something (not a bare title or a party line)."""
    texts = [" ".join(c.text.split())[:CLAUSE_QUERY_CHARS] for c in clauses]
    return [t for t in texts if len(t) >= 60][:MAX_CLAUSE_QUERIES]


def _around(parts: list[Passage], hit: Passage) -> list[Passage]:
    """The hit's part first, then its neighbours, at most ``MAX_PARTS_PER_HIT`` in all."""
    index = next((i for i, p in enumerate(parts) if p.passage_id == hit.passage_id), None)
    if index is None:
        return [hit]
    near = sorted(range(len(parts)), key=lambda i: (abs(i - index), i))[:MAX_PARTS_PER_HIT]
    return [parts[i] for i in sorted(near, key=lambda i: (i != index, i))]


def _labels(sources: object, count: int) -> tuple[int, ...]:
    """``["S2", "3", 4]`` -> (2, 3, 4), keeping only labels of the given passages."""
    items = sources if isinstance(sources, list) else [sources]
    text = " ".join(f"[{item}]" for item in items if isinstance(item, (str, int)))
    return tuple(cited_labels(text, count))


async def list_requirements(
    deps: AgentDeps,
    budget: Budget,
    instruction: str,
    doc_type: str,
    language: Language,
    passages: list[Passage],
    trace: Trace,
    clauses: list[Clause] | None = None,
    *,
    sections: Sequence[str] = (),
    limit: int = MAX_REQUIREMENTS,
) -> list[Requirement]:
    started = time.perf_counter()
    outline = [(c.id, c.title, c.text) for c in clauses or []]
    system, user = build_requirements_prompt(
        instruction, doc_type, language, passages, outline=outline, sections=sections, limit=limit
    )
    result = await budget.call(deps.generator, system, user)
    data = json_object(result.text) if result.ok else None
    requirements: list[Requirement] = []
    for item in (data or {}).get("requirements") or []:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        labels = _labels(item.get("sources"), len(passages))
        if labels and item["text"].strip():  # no passage, no requirement
            kind = "duty" if str(item.get("kind") or "").strip().lower() == "duty" else "content"
            requirements.append(
                Requirement(len(requirements) + 1, item["text"].strip(), labels, kind)
            )
    requirements = requirements[:limit]
    trace.add(
        "plan",
        f"Checklist: {len(requirements)} requirement(s)",
        detail={
            "requirements": [
                {
                    "id": r.id,
                    "text": r.text,
                    "kind": r.kind,
                    "passages": [passages[n - 1].passage_id for n in r.labels],
                }
                for r in requirements
            ],
            "error": None if data else (result.error or "invalid_reply"),
        },
        passages=list(
            dict.fromkeys(passages[n - 1].passage_id for r in requirements for n in r.labels)
        ),
        llm_calls=result.usage.llm_calls,
        duration_ms=_ms(started),
    )
    if not requirements:
        raise Refuse(
            "no_rules" if result.ok else "unavailable", "refused" if result.ok else "fallback"
        )
    return requirements


async def check_requirements(
    deps: AgentDeps,
    budget: Budget,
    instruction: str,
    doc_type: str,
    language: Language,
    requirements: list[Requirement],
    clauses: list[Clause],
    trace: Trace,
) -> list[Finding]:
    by_clause = {c.id: c for c in clauses}
    findings: list[Finding] = []
    for start in range(0, len(requirements), CHECK_BATCH):
        batch = requirements[start : start + CHECK_BATCH]
        if budget.left <= 1:  # keep one call for the verifier
            break
        started = time.perf_counter()
        system, user = build_check_prompt(
            instruction,
            doc_type,
            language,
            [(r.id, r.text) for r in batch],
            [(c.id, c.text) for c in clauses],
        )
        result = await budget.call(deps.generator, system, user)
        data = json_object(result.text) if result.ok else None
        by_id = {r.id: r for r in batch}
        found: list[Finding] = []
        duties: list[int] = []  # a party's duty judged "missing": not a clause the document lacks
        for item in (data or {}).get("findings") or []:
            if not isinstance(item, dict):
                continue
            requirement = by_id.pop(_int(item.get("id")), None)
            status = str(item.get("status") or "").strip().lower()
            if requirement is None or status not in _STATUSES:
                continue
            if status == "missing" and requirement.kind == "duty":
                duties.append(requirement.id)
                continue
            found.append(_finding(requirement, status, item, by_clause, clauses))
        findings += found
        trace.add(
            "check",
            f"Check {len(batch)} requirement(s): "
            + ", ".join(f"{sum(f.status == s for f in found)} {s}" for s in _STATUSES),
            detail={
                "findings": [
                    {
                        "requirement": f.requirement.id,
                        "status": f.status,
                        "clause": f.clause.id if f.clause else None,
                        "quote": f.quote,
                        "issue": f.issue,
                        "fix": f.fix,
                    }
                    for f in found
                ],
                "not_judged": sorted(by_id),
                "duties_not_missing": duties,
                "error": None if data else (result.error or "invalid_reply"),
            },
            llm_calls=result.usage.llm_calls,
            duration_ms=_ms(started),
        )
    return findings


def _int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value)
    return None


def _text(value: object, limit: int = 1200) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def _finding(
    requirement: Requirement,
    status: Status,
    item: dict,
    by_clause: dict[str, Clause],
    clauses: list[Clause],
) -> Finding:
    """A finding whose quote is really in the document (else no quote is shown)."""
    quote = _text(item.get("quote"), 400)
    clause = by_clause.get(_text(item.get("clause")).upper().strip("[]"))
    located = find_quote(quote, clauses) if quote else None
    if located is not None:
        clause = located
    else:
        quote = ""
    if status == "missing":
        clause, quote = None, ""
    issue = _text(item.get("issue")) if status != "satisfied" else ""
    fix = _text(item.get("fix"), 2000) if status != "satisfied" else ""
    return Finding(requirement, status, clause, quote, issue, fix)


def _merge_repeats(findings: list[Finding], passages: list[Passage]) -> list[Finding]:
    """One finding per clause and text: a rule the checklist split in two (a tax number, then
    the tax returns) flags the same words of one clause twice, under one or two articles of the
    same text. The first finding is kept and cites the articles of both. Its issue and fix gain
    the second's when they say something else: one article can set two rules for one clause
    (Algerian law, and an amicable settlement first), and the second must not vanish."""
    kept: list[Finding] = []
    for finding in findings:
        twin = next((k for k in kept if _repeats(k, finding, passages)), None)
        if twin is None:
            kept.append(finding)
            continue
        labels = tuple(dict.fromkeys(twin.requirement.labels + finding.requirement.labels))
        merged = replace(
            twin,
            requirement=replace(twin.requirement, labels=labels),
            issue=_joined(twin.issue, finding.issue),
            fix=_joined(twin.fix, finding.fix),
        )
        kept[kept.index(twin)] = merged
    return kept


def _joined(first: str, second: str) -> str:
    """``first``, then ``second`` unless one already says the other."""
    a, b = " ".join(first.split()), " ".join(second.split())
    if not b or b in a:
        return first
    if not a or a in b:
        return second
    return f"{first.rstrip()} {second.strip()}"


def _repeats(first: Finding, other: Finding, passages: list[Passage]) -> bool:
    if first.status != other.status or first.status == "satisfied":
        return False
    if first.clause is None and other.clause is None:
        # Two missing rules citing the same articles: one article that asks for several
        # provisions (force majeure: deadlines suspended, no late penalties, the certificate),
        # which the checklist split. One missing clause, with every issue and fix kept.
        return _articles(first, passages) == _articles(other, passages)
    if first.clause is None or other.clause is None or first.clause.id != other.clause.id:
        return False
    if first.requirement.labels == other.requirement.labels:
        return True
    a, b = " ".join(first.quote.split()), " ".join(other.quote.split())
    same_words = bool(a and b) and (a in b or b in a)
    texts = {passages[n - 1].text_key for n in first.requirement.labels}
    return same_words and any(passages[n - 1].text_key in texts for n in other.requirement.labels)


def _articles(finding: Finding, passages: list[Passage]) -> set[tuple[str, str | None]]:
    cited = (passages[n - 1] for n in finding.requirement.labels)
    return {(p.text_key, p.article) for p in cited}


async def _verify(
    deps: AgentDeps,
    budget: Budget,
    findings: list[Finding],
    passages: list[Passage],
    trace: Trace,
) -> list[Finding]:
    """Drop flagged findings whose passages do not state the requirement (FR-6 step 6)."""
    flagged = [f for f in findings if f.status != "satisfied"]
    if not flagged or not deps.verify or budget.left <= 0:
        return findings
    started = time.perf_counter()
    verdicts = await verify_claims(
        [(f.requirement.text, f.requirement.labels) for f in flagged],
        passages,
        lambda system, user: budget.call(deps.generator, system, user),
    )
    dropped = {id(f) for f, ok in zip(flagged, verdicts.supported, strict=True) if ok is False}
    trace.add(
        "verify",
        f"Verify: skipped ({verdicts.error}), findings kept"
        if verdicts.error
        else f"Verify: dropped {len(dropped)} of {len(flagged)} finding(s)",
        detail={
            "dropped": [f.requirement.text for f in flagged if id(f) in dropped],
            "dropped_requirements": [f.requirement.id for f in flagged if id(f) in dropped],
            "error": verdicts.error,
        },
        llm_calls=verdicts.usage.llm_calls,
        duration_ms=_ms(started),
    )
    return [f for f in findings if id(f) not in dropped]


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)

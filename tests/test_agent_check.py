"""The document check agent on a fictional contract with planted defects, with a scripted LLM."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.legal_helpers import PASSAGES_JSONL, make_passage_retriever, passage
from tests.test_agent_qa import ScriptedLLM, label_of
from tests.test_agent_verify import verdict
from workbench.agent import AgentDeps, solve
from workbench.agent.check import Finding, Requirement, _merge_repeats
from workbench.agent.document import Clause
from workbench.legal.models import Citation, Task
from workbench.llm.client import GenerationResult, GenerationUsage

FILES_DIR = PASSAGES_JSONL.parent  # the task file's directory: files/… is relative to it
DEX3 = passage("f2025090.dex-25-9002.art3.0")
ART12BIS = passage("f2025090.loi-25-9001.art12bis.0")
ARRETE = passage("f2025090.arr-20251113-1.art2.0")

CLASSIFY = json.dumps(
    {
        "doc_type": "contrat de travail à durée déterminée",
        "domain": "droit du travail",
        "queries": [
            {"text": "durée maximale du contrat à durée déterminée", "language": "fr"},
            {"text": "période d'essai des cadres", "language": "fr"},
            {"text": "licenciement faute grave entretien préalable", "language": "fr"},
            {"text": "registre du personnel conservation", "language": "fr"},
            {"text": "مدة عقد العمل محدد المدة", "language": "ar"},
        ],
    }
)


def requirements(system):
    def item(n, text, snippet):
        return {"id": n, "text": text, "sources": [label_of(system, snippet)[1:-1]]}

    return json.dumps(
        {
            "requirements": [
                item(1, "Le CDD ne peut excéder 36 mois.", "(36)"),
                item(2, "L'essai des cadres ne peut excéder 6 mois.", "six (6)"),
                item(3, "Un entretien préalable précède le licenciement.", "préalable, dont"),
                item(4, "Le registre du personnel est conservé 10 ans.", "dix (10)"),
                {"id": 5, "text": "Le contrat est rédigé en arabe.", "sources": ["S99"]},
            ]
        }
    )


def finding(n, status, clause=None, quote="", issue="", fix=""):
    return {"id": n, "status": status, "clause": clause, "quote": quote, "issue": issue, "fix": fix}


def check(*findings):
    return json.dumps({"findings": list(findings)})


DEFECTS = check(
    finding(
        1,
        "contradicted",
        "C3",
        "une durée de quarante-huit (48) mois",
        "La durée dépasse le maximum légal.",
        "Le présent contrat est conclu pour [DURÉE ≤ 36] mois.",
    ),
    finding(
        2,
        "contradicted",
        "C4",
        "période d'essai de neuf (9) mois",
        "L'essai dépasse six mois pour un cadre.",
        "Période d'essai de six (6) mois.",
    ),
    finding(
        3,
        "contradicted",
        "C5",
        "le salarié peut être licencié à tout moment",  # not in the document
        "Pas d'entretien préalable.",
        "Le licenciement est précédé d'un entretien préalable.",
    ),
    finding(
        4,
        "missing",
        issue="Aucune clause sur le registre du personnel.",
        fix="[NOM DE L'EMPLOYEUR] tient un registre du personnel.",
    ),
)


def read_text(path: Path):
    async def reader(_path):
        return [(1, path.read_text(encoding="utf-8"))]

    return reader


@pytest.fixture
async def retriever(tmp_path):
    retriever = await make_passage_retriever(tmp_path)
    yield retriever
    await retriever.client.close()


def deps(retriever, llm, *, verify=True, reader=None):
    return AgentDeps(
        retriever=retriever,
        generator=llm,
        model="fake/model",
        verify=verify,
        read_document=reader or read_text(FILES_DIR / "files" / "d01_cdd.txt"),
    )


TASK = Task(id="d01", document="files/d01_cdd.txt", instruction="Vérifie ce contrat de travail.")


async def test_planted_defects_are_found_with_articles_quotes_and_fixes(retriever):
    llm = ScriptedLLM(CLASSIFY, requirements, DEFECTS, verdict(True, True, False, True))
    record, trace = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))

    assert not record.refused
    answer = record.answer
    assert answer.count("[NON CONFORME]") == 2 and answer.count("[MANQUANT]") == 1
    assert (
        "1. [NON CONFORME] La durée dépasse le maximum légal. (Décret exécutif n° 25-9002, art. 3)"
        in answer
    )
    assert "Clause C3 (p. 1) : « une durée de quarante-huit (48) mois »" in answer
    assert "Correction proposée : Le présent contrat est conclu pour [DURÉE ≤ 36] mois." in answer
    assert "[NOM DE L'EMPLOYEUR]" in answer  # placeholders survive rendering
    assert "entretien" not in answer  # the finding the verifier rejected is gone
    assert record.citations == [
        Citation(text="Décret exécutif n° 25-9002", article="3"),
        Citation(text="Loi n° 25-9001", article="12 bis"),
        Citation(text="Arrêté du 13 novembre 2025", article="2"),
    ]
    assert record.passages == [DEX3.passage_id, ART12BIS.passage_id, ARRETE.passage_id]
    kinds = [s.kind for s in trace.steps]
    # the rules, then the rest of the governing text's (the text most passages come from)
    assert kinds == ["read", "plan", "search", "search", "plan", "check", "verify", "answer"]
    assert trace.steps[3].detail["filter"] == ["loi-25-9001"]
    assert trace.llm_calls == 4 and trace.outcome == "answered"
    checklist = trace.steps[4].detail["requirements"]
    assert [r["id"] for r in checklist] == [1, 2, 3, 4]  # the one citing S99 was dropped
    rejected = trace.steps[6].detail["dropped_requirements"]

    report = trace.steps[-1]  # what the UI shows: the verified findings, joined
    assert report.title == "Report: 3 issue(s), 0 requirement(s) met"
    findings = report.detail["findings"]
    assert [f["status"] for f in findings] == ["contradicted", "contradicted", "missing"]
    assert rejected and all(f["requirement"] not in rejected for f in findings)
    first = findings[0]
    assert first["clause"] == {"id": "C3", "title": first["clause"]["title"], "page": 1}
    assert first["quote"] == "une durée de quarante-huit (48) mois"
    assert first["issue"] == "La durée dépasse le maximum légal."
    assert first["citations"] == [{"text": "Décret exécutif n° 25-9002", "article": "3"}]
    assert first["passages"] == [DEX3.passage_id]
    assert report.passages == record.passages


async def test_a_quote_not_in_the_document_is_not_shown(retriever):
    llm = ScriptedLLM(CLASSIFY, requirements, DEFECTS, verdict(True, True, True, True))
    record, trace = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert "licencié à tout moment" not in record.answer
    findings = trace.steps[5].detail["findings"]
    assert findings[2]["clause"] == "C5" and findings[2]["quote"] == ""


async def test_a_compliant_document_lists_what_it_satisfies(retriever):
    satisfied = check(*(finding(i, "satisfied", "C2") for i in (1, 2, 3, 4)))
    llm = ScriptedLLM(CLASSIFY, requirements, satisfied)
    record, trace = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert not record.refused
    assert "Aucun manquement ni non-conformité" in record.answer
    assert "Points conformes :" in record.answer and len(record.citations) == 4
    assert trace.llm_calls == 3  # nothing flagged: no verifier call


async def test_not_applicable_requirements_are_neither_findings_nor_compliant(retriever):
    verdicts = check(
        finding(1, "contradicted", "C3", "quarante-huit (48) mois", "Trop long.", "36 mois."),
        finding(2, "not_applicable"),
        finding(3, "not_applicable"),
        finding(4, "not_applicable"),
    )
    llm = ScriptedLLM(CLASSIFY, requirements, verdicts, verdict(True))
    record, _ = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert record.answer.count("[NON CONFORME]") == 1
    assert "Points conformes" not in record.answer
    assert record.citations == [Citation(text="Décret exécutif n° 25-9002", article="3")]


async def test_the_checklist_sees_the_document_outline(retriever):
    llm = ScriptedLLM(CLASSIFY, requirements, DEFECTS, verdict(True, True, True, True))
    await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    classify_system = llm.prompts[0][0]
    requirements_user = llm.prompts[1][1]
    assert "written in French" in classify_system
    assert "Document outline" in requirements_user and "Licenciement" in requirements_user
    assert "quarante-huit (48) mois" in requirements_user  # a clause's opening, not its title only
    assert "Sections of the document to draft" not in requirements_user  # drafts only
    assert "at most 12 requirements" in llm.prompts[1][0]


def test_one_clause_flagged_twice_under_one_text_is_one_finding_citing_both_articles():
    clause = Clause("C4", "Obligations fiscales", "dispensé de tout NIF et de toute déclaration", 1)
    passages = [
        SimpleNamespace(text_key=k, article=a)
        for k, a in (("loi-22-23", "10"), ("loi-22-23", "11"), ("dex-21-204", "3"))
    ]
    nif = Requirement(1, "Obtenir un NIF.", (1,))
    returns = Requirement(2, "Déclarer le chiffre d'affaires.", (1,))
    social = Requirement(3, "Se déclarer à la sécurité sociale.", (2,))
    other = Requirement(4, "Une règle d'un autre texte.", (3,))
    findings = [
        Finding(nif, "contradicted", clause, "dispensé de tout NIF", "a", "b"),
        Finding(returns, "contradicted", clause, "dispensé", "c", "d"),  # same article
        Finding(social, "contradicted", clause, "dispensé de tout NIF et de toute", "e", "f"),
        Finding(other, "contradicted", clause, "dispensé de tout NIF", "g", "h"),
        Finding(nif, "missing", None, "", "i", "j"),
        Finding(returns, "missing", None, "", "k", "l"),
    ]
    kept = _merge_repeats(findings, passages)
    assert [(f.requirement.id, f.status, f.issue) for f in kept] == [
        (1, "contradicted", "a c e"),  # the three rules of one text on one clause
        (4, "contradicted", "g"),  # another text: another finding
        (1, "missing", "i k"),  # two missing rules of one article: one missing clause
    ]
    assert kept[0].requirement.labels == (1, 2)  # cites both articles of the text
    assert kept[0].issue == "a c e" and kept[0].fix == "b d f"  # no rule's issue is lost


def test_missing_rules_of_one_article_are_one_finding_and_other_articles_stay_apart():
    passages = [SimpleNamespace(text_key="loi-23-12", article=a) for a in ("60", "60", "84", "85")]
    local = Requirement(1, "Préférer le produit local.", (1,))
    environment = Requirement(2, "Protéger l'environnement.", (2,))  # another part of art. 60
    force = Requirement(3, "La force majeure suspend les délais.", (3,))
    penalties = Requirement(4, "Pas de pénalités en cas de force majeure.", (3,))
    other = Requirement(5, "Une règle des articles 84 et 85.", (3, 4))
    findings = [
        Finding(local, "missing", None, "", "Pas de produit local.", "Ajouter A."),
        Finding(force, "missing", None, "", "Pas de force majeure.", "Ajouter B."),
        Finding(environment, "missing", None, "", "Pas d'environnement.", "Ajouter C."),
        Finding(penalties, "missing", None, "", "Pas d'exonération.", "Ajouter D."),
        Finding(other, "missing", None, "", "Autre.", "Ajouter E."),
    ]
    kept = _merge_repeats(findings, passages)
    assert [(f.requirement.id, f.issue) for f in kept] == [
        (1, "Pas de produit local. Pas d'environnement."),  # both art. 60
        (3, "Pas de force majeure. Pas d'exonération."),  # both art. 84
        (5, "Autre."),  # arts. 84 and 85: not the same articles
    ]
    assert kept[0].fix == "Ajouter A. Ajouter C."


def test_a_repeated_issue_is_not_written_twice():
    clause = Clause("C11", "Litiges", "droit français, arbitrage à Genève", 1)
    law = Requirement(1, "Le droit algérien s'applique.", (4,))
    amicable = Requirement(2, "Un règlement amiable est prévu d'abord.", (4,))
    same = Finding(law, "contradicted", clause, "droit français", "Droit étranger.", "Droit DZ.")
    again = Finding(amicable, "contradicted", clause, "droit français", "Droit étranger.", "")
    passages = [SimpleNamespace(text_key="loi-23-12")] * 4
    (kept,) = _merge_repeats([same, again], passages)
    assert kept.issue == "Droit étranger." and kept.fix == "Droit DZ."


async def test_a_party_duty_judged_missing_is_not_a_finding(retriever):
    def with_a_duty(system):
        data = json.loads(requirements(system))
        data["requirements"][3]["kind"] = "duty"  # the personnel register: the employer's act
        return json.dumps(data)

    llm = ScriptedLLM(CLASSIFY, with_a_duty, DEFECTS, verdict(True, True, True))
    record, trace = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert "[MANQUANT]" not in record.answer and "registre du personnel" not in record.answer
    check = next(s for s in trace.steps if s.kind == "check")
    assert check.detail["duties_not_missing"] == [4]
    assert trace.steps[4].detail["requirements"][3]["kind"] == "duty"


async def test_an_arabic_instruction_gets_an_arabic_report(retriever):
    llm = ScriptedLLM(CLASSIFY, requirements, DEFECTS, verdict(True, True, True, True))
    task = Task(id="d02", document="files/d01_cdd.txt", instruction="تحقق من مطابقة هذا العقد.")
    record, _ = await solve(task, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert "[غير مطابق]" in record.answer and "[ناقص]" in record.answer
    assert "(المرسوم التنفيذي رقم 25-9002، المادة 3)" in record.answer
    assert record.citations[0] == Citation(text="المرسوم التنفيذي رقم 25-9002", article="3")


async def test_a_failed_classification_still_searches_with_the_instruction(retriever):
    first = json.dumps({"requirements": [{"id": 1, "text": "Règle du passage", "sources": ["S1"]}]})
    llm = ScriptedLLM("pas du JSON", first, check(finding(1, "satisfied", "C2")))
    record, trace = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert "failed" in trace.steps[1].title
    queries = trace.steps[2].detail["queries"]
    assert queries[-1] == "Vérifie ce contrat de travail."  # the instruction searches last
    assert any("quarante-huit (48) mois" in q for q in queries)  # and each clause by its text
    assert not record.refused and trace.outcome == "answered"


async def test_a_verifier_failure_keeps_the_findings(retriever):
    failed = GenerationResult(None, GenerationUsage(llm_calls=1), "provider_5xx")
    llm = ScriptedLLM(CLASSIFY, requirements, DEFECTS, failed)
    record, trace = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert record.answer.count("[NON CONFORME]") == 3
    assert "skipped" in next(s for s in trace.steps if s.kind == "verify").title


async def test_rules_that_all_do_not_apply_refuse_as_uncheckable_not_as_a_service_failure(
    retriever,
):
    verdicts = check(*(finding(n, "not_applicable") for n in (1, 2, 3, 4)))
    llm = ScriptedLLM(CLASSIFY, requirements, verdicts)
    record, trace = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert record.refused and trace.outcome == "refused"
    assert "ne permettent pas de vérifier" in record.answer


async def test_a_check_with_no_usable_reply_is_a_fallback(retriever):
    llm = ScriptedLLM(CLASSIFY, requirements, "not json")
    record, trace = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert record.refused and trace.outcome == "fallback"


async def test_no_requirement_with_a_source_is_a_refusal(retriever):
    none = json.dumps({"requirements": [{"id": 1, "text": "Règle", "sources": ["S99"]}]})
    record, trace = await solve(
        TASK, base_dir=FILES_DIR, deps=deps(retriever, ScriptedLLM(CLASSIFY, none))
    )
    assert record.refused and trace.outcome == "refused"


async def test_a_missing_file_is_refused_without_a_call(retriever):
    llm = ScriptedLLM()
    task = Task(id="d03", document="files/absent.pdf", instruction="Vérifie.")
    record, trace = await solve(task, base_dir=FILES_DIR, deps=deps(retriever, llm))
    assert record.refused and "introuvable" in record.answer
    assert llm.prompts == [] and trace.steps[-1].kind == "error"


async def test_an_unreadable_file_is_refused(retriever):
    async def broken(_path):
        raise ValueError("encrypted")

    record, trace = await solve(
        TASK, base_dir=FILES_DIR, deps=deps(retriever, ScriptedLLM(), reader=broken)
    )
    assert record.refused and "lu" in record.answer
    assert trace.steps[-1].title == "Document unreadable: ValueError"


async def test_the_document_is_fenced_as_untrusted(retriever):
    llm = ScriptedLLM(CLASSIFY, requirements, DEFECTS, verdict(True, True, True, True))
    await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    check_user = llm.prompts[2][1]
    assert "Document (untrusted):\n```document\n[C1]" in check_user
    assert "[C3]\nArticle 2 — Durée" in check_user


def test_a_hit_brings_its_neighbouring_parts_not_its_whole_annex():
    from workbench.agent.check import _around

    parts = [ART12BIS.model_copy(update={"passage_id": f"p.{i}", "part": i}) for i in range(9)]
    assert [p.part for p in _around(parts, parts[5])] == [5, 4, 6]
    assert [p.part for p in _around(parts, parts[0])] == [0, 1, 2]
    assert _around(parts[:1], DEX3) == [DEX3]  # not among the parts: the hit alone


async def test_article_passages_come_before_annex_parts_that_cannot_be_cited():
    from types import SimpleNamespace

    from workbench.agent.check import retrieve_rules
    from workbench.legal.models import Trace
    from workbench.retrieval.passages import PassageHit

    annex = [
        ART12BIS.model_copy(update={"passage_id": f"x.annex1.{i}", "article": None})
        for i in range(30)
    ]

    class Retriever:
        async def retrieve(self, query, top_n):
            ranked = [*annex[: top_n - 1], DEX3]  # the citable article ranks last
            return [PassageHit(p, 1.0, i) for i, p in enumerate(ranked)]

        async def article(self, passage):
            return [passage]

    trace = Trace(task_id="d", task_kind="document", language="fr", model="test")
    passages = await retrieve_rules(SimpleNamespace(retriever=Retriever()), ["q"], trace)
    assert passages[0] == DEX3
    queries = [f"q{i}" for i in range(12)]  # many queries: the cap, not the hits, sets the size
    capped = await retrieve_rules(SimpleNamespace(retriever=Retriever()), queries, trace, limit=3)
    assert len(capped) == 3  # a draft keeps a smaller context than a check


async def test_the_check_and_draft_passage_caps_come_from_settings(monkeypatch):
    from types import SimpleNamespace

    from workbench.agent.check import retrieve_rules
    from workbench.agent.draft import _rules
    from workbench.config import get_settings
    from workbench.legal.models import Trace
    from workbench.retrieval.passages import PassageHit

    pool = [ART12BIS.model_copy(update={"passage_id": f"p.{i}", "part": i}) for i in range(60)]

    class Retriever:
        async def retrieve(self, query, top_n, **_):
            start = int(query[1:]) * top_n
            return [PassageHit(p, 1.0, i) for i, p in enumerate(pool[start : start + top_n])]

        async def article(self, passage):
            return [passage]

    deps = SimpleNamespace(retriever=Retriever())
    queries = [f"q{i}" for i in range(12)]
    trace = Trace(task_id="d", task_kind="document", language="fr", model="test")

    get_settings.cache_clear()
    assert len(await retrieve_rules(deps, queries, trace)) == 32  # the default
    monkeypatch.setenv("CHECK_MAX_PASSAGES", "10")
    monkeypatch.setenv("DRAFT_MAX_PASSAGES", "12")
    get_settings.cache_clear()
    try:
        assert len(await retrieve_rules(deps, queries, trace)) == 10
        # Below the first search's 16, the draft stops after that search
        assert len(await _rules(deps, queries, [], trace)) == 12
    finally:
        monkeypatch.delenv("CHECK_MAX_PASSAGES")
        monkeypatch.delenv("DRAFT_MAX_PASSAGES")
        get_settings.cache_clear()


async def test_the_planned_queries_search_before_the_generic_instruction(retriever):
    llm = ScriptedLLM(CLASSIFY, requirements, DEFECTS, verdict(True, True, True, True))
    _, trace = await solve(TASK, base_dir=FILES_DIR, deps=deps(retriever, llm))
    search = next(s for s in trace.steps if s.kind == "search")
    assert search.detail["queries"][-1] == TASK.instruction
    assert search.detail["queries"][0] == json.loads(CLASSIFY)["queries"][0]["text"]

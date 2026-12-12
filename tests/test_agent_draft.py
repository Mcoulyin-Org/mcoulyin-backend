"""The drafting agent on a fictional brief, with a scripted LLM."""

import json

import pytest

from tests.legal_helpers import make_passage_retriever, passage
from tests.test_agent_check import CLASSIFY, check, finding, requirements
from tests.test_agent_qa import ScriptedLLM, label_of
from tests.test_agent_verify import verdict
from workbench.agent import AgentDeps, solve
from workbench.agent.draft import split_notes
from workbench.agent.draft_templates import by_key
from workbench.legal.models import Citation, Task
from workbench.llm.client import GenerationResult, GenerationUsage

DEX3 = passage("f2025090.dex-25-9002.art3.0")
ART12BIS = passage("f2025090.loi-25-9001.art12bis.0")
ART20 = passage("f2025090.loi-25-9001.art20.0")
ARRETE = passage("f2025090.arr-20251113-1.art2.0")
NOTE = "Points d'attention"

PLAN = json.dumps(
    {
        "doc_type": "contrat de travail à durée déterminée",
        "parties": ["employeur", "salarié"],
        "facts": ["durée de 30 mois", "poste de cadre comptable"],
        "missing": ["nom de l'employeur", "date de début", "salaire"],
        "queries": json.loads(CLASSIFY)["queries"],
    }
)
KEEP_ALL = json.dumps({"exclude": []})


def first_draft(system):
    dex, essai = label_of(system, "(36)"), label_of(system, "six (6)")
    licenciement = label_of(system, "préalable, dont")
    return (
        "# Contrat de travail à durée déterminée\n\n"
        "**Article 1 — Parties.** Entre [NOM DE L'EMPLOYEUR] et [NOM DU SALARIÉ].\n\n"
        f"**Article 2 — Durée.** Le contrat est conclu pour trente (30) mois, dans la limite "
        f"de trente-six (36) mois {dex}.\n\n"
        f"**Article 3 — Essai.** La période d'essai ne peut excéder six (6) mois {essai}.\n\n"
        f"**Article 4 — Licenciement.** Le licenciement pour faute grave est précédé d'un "
        f"entretien préalable {licenciement}."
    )


def revision(llm):
    """The revision adds the missing register clause to the draft it was sent."""

    def reply(system):
        draft = llm.prompts[-1][1].split("```draft\n", 1)[1].split("\n```", 1)[0]
        return (
            f"{draft}\n\n**Article 5 — Registre.** [NOM DE L'EMPLOYEUR] tient un registre du "
            f"personnel conservé pendant dix (10) ans {label_of(system, 'dix (10)')}."
        )

    return reply


SELF_CHECK = check(
    finding(1, "satisfied", "C3"),
    finding(2, "satisfied", "C4"),
    finding(3, "satisfied", "C5"),
    finding(4, "missing", issue="Pas de registre du personnel.", fix="Ajouter le registre."),
)
CLEAN = check(*(finding(i, "satisfied", "C3") for i in (1, 2, 3, 4)))

BRIEF = Task(
    id="b01",
    brief="Société fictive de comptabilité à Blida ; poste de cadre comptable pour 30 mois.",
    instruction="Rédige un contrat de travail à durée déterminée.",
)


@pytest.fixture
async def retriever(tmp_path):
    retriever = await make_passage_retriever(tmp_path)
    yield retriever
    await retriever.client.close()


def deps(retriever, llm, *, verify=True):
    return AgentDeps(retriever=retriever, generator=llm, model="fake/model", verify=verify)


async def test_a_brief_becomes_a_sourced_draft_fixed_by_its_self_check(retriever):
    llm = ScriptedLLM(PLAN, KEEP_ALL, requirements, first_draft, SELF_CHECK)
    llm.replies += [revision(llm), verdict(True, True, True, True)]
    record, trace = await solve(BRIEF, deps=deps(retriever, llm))

    assert not record.refused
    answer = record.answer
    assert answer.startswith("# Contrat de travail à durée déterminée")
    assert "Entre [NOM DE L'EMPLOYEUR] et [NOM DU SALARIÉ]." in answer  # placeholders kept
    assert "trente-six (36) mois (Décret exécutif n° 25-9002, art. 3)." in answer
    assert "**Article 5 — Registre.**" in answer  # added by the revision
    assert "(Arrêté du 13 novembre 2025, art. 2)" in answer
    assert (
        "**Informations à compléter**\n- nom de l'employeur\n- date de début\n- salaire" in answer
    )
    assert record.citations == [
        Citation(text="Décret exécutif n° 25-9002", article="3"),
        Citation(text="Loi n° 25-9001", article="12 bis"),
        Citation(text="Loi n° 25-9001", article="20"),
        Citation(text="Arrêté du 13 novembre 2025", article="2"),
    ]
    assert record.passages == [
        DEX3.passage_id,
        ART12BIS.passage_id,
        ART20.passage_id,
        ARRETE.passage_id,
    ]
    kinds = [s.kind for s in trace.steps]
    assert kinds == [
        *("plan", "search", "plan", "search", "plan"),
        *("draft", "check", "draft", "verify", "answer"),
    ]
    assert trace.llm_calls == 7 and trace.outcome == "answered"
    first, governing = trace.steps[1], trace.steps[3]
    assert first.detail["queries"][-1] == BRIEF.brief  # the brief searches, not the instruction
    assert governing.detail["filter"] == ["loi-25-9001"]  # most citable passages come from it
    assert not set(first.passages) & set(governing.passages)
    template = by_key(trace.steps[0].title.split("(")[1].split(")")[0])
    sections = [f"{s} {template.name['fr']}" for s in template.sections["fr"]]
    # one query per template section, in the governing text only, after the planned ones
    assert governing.detail["queries"][-len(sections) - 1 : -1] == sections
    assert not set(sections) & set(first.detail["queries"])
    checklist_system, checklist_user = llm.prompts[2]
    assert (
        "Sections of the document to draft:\n"
        + "\n".join(f"- {s}" for s in template.sections["fr"])
        in checklist_user
    )  # one rule per section first
    assert "at most 16 requirements" in checklist_system

    ready = trace.steps[-1].detail  # what the UI shows, in parts
    assert (
        ready["document"].startswith("# Contrat de travail")
        and "Informations" not in (ready["document"])
    )
    assert ready["missing"] == ["nom de l'employeur", "date de début", "salaire"]
    assert ready["placeholders"] == ["[NOM DE L'EMPLOYEUR]", "[NOM DU SALARIÉ]"]
    assert ready["notes"] == []
    assert ready["citations"] == [c.model_dump() for c in record.citations]
    assert trace.steps[-1].passages == record.passages


async def test_a_clean_self_check_needs_no_revision(retriever):
    llm = ScriptedLLM(PLAN, KEEP_ALL, requirements, first_draft, CLEAN, verdict(True, True, True))
    record, trace = await solve(BRIEF, deps=deps(retriever, llm))
    assert not record.refused and "Article 5" not in record.answer
    assert [s.kind for s in trace.steps].count("draft") == 1 and trace.llm_calls == 6


async def test_the_verifier_drops_an_obligation_its_passage_does_not_state(retriever):
    llm = ScriptedLLM(PLAN, KEEP_ALL, requirements, first_draft, CLEAN, verdict(True, False, True))
    record, trace = await solve(BRIEF, deps=deps(retriever, llm))
    assert "période d'essai" not in record.answer
    assert Citation(text="Loi n° 25-9001", article="12 bis") not in record.citations
    assert next(s for s in trace.steps if s.kind == "verify").detail["dropped"]


async def test_a_revision_that_loses_its_labels_is_not_used(retriever):
    llm = ScriptedLLM(
        PLAN, KEEP_ALL, requirements, first_draft, SELF_CHECK, "Texte sans étiquette."
    )
    record, trace = await solve(BRIEF, deps=deps(retriever, llm, verify=False))
    assert "Texte sans étiquette" not in record.answer
    assert "first draft kept" in trace.steps[-2].title


async def test_a_failed_draft_call_is_a_fallback_refusal(retriever):
    failed = GenerationResult(None, GenerationUsage(llm_calls=1), "provider_5xx")
    record, trace = await solve(
        BRIEF, deps=deps(retriever, ScriptedLLM(PLAN, KEEP_ALL, requirements, failed))
    )
    assert record.refused and trace.outcome == "fallback"
    assert "rédigé" in record.answer


async def test_an_arabic_brief_gets_arabic_references_and_assumptions(retriever):
    llm = ScriptedLLM(PLAN, KEEP_ALL, requirements, first_draft, CLEAN, verdict(True, True, True))
    task = Task(id="b02", brief="شركة وهمية للمحاسبة", instruction="اكتب عقد عمل محدد المدة.")
    record, _ = await solve(task, deps=deps(retriever, llm))
    assert "(المرسوم التنفيذي رقم 25-9002، المادة 3)" in record.answer
    assert "**معلومات يجب استكمالها**" in record.answer
    assert "Answer" not in llm.prompts[3][0]  # the draft prompt, not the Q&A one
    assert "Write the document in Arabic" in llm.prompts[3][1]


async def test_a_draft_without_any_source_is_refused(retriever):
    unsourced = "# Contrat\n\nArticle 1. Entre [NOM DE L'EMPLOYEUR] et [NOM DU SALARIÉ]."
    llm = ScriptedLLM(PLAN, KEEP_ALL, requirements, unsourced, CLEAN)
    record, trace = await solve(BRIEF, deps=deps(retriever, llm, verify=False))
    assert record.refused and trace.outcome == "refused"


def draft_with_note(system):
    """The brief asked for a 12-month trial: the draft caps it and says so in a closing note."""
    return (
        first_draft(system)
        + "\n\n**Points d'attention**\n- Le brief demande une période d'essai de douze (12) mois."
        f" La période d'essai ne peut excéder six (6) mois {label_of(system, 'six (6)')}."
    )


async def test_a_brief_request_the_law_forbids_is_flagged_outside_the_self_check(retriever):
    llm = ScriptedLLM(
        PLAN, KEEP_ALL, requirements, draft_with_note, CLEAN, verdict(True, True, True, True)
    )
    record, trace = await solve(BRIEF, deps=deps(retriever, llm))
    self_check_prompt = llm.prompts[4][1]
    verify_prompt = llm.prompts[5]
    assert "douze (12)" not in self_check_prompt  # the note is not a clause to check
    assert "4. La période d'essai ne peut excéder six (6) mois." in verify_prompt[1]  # its rule is
    assert "douze (12)" not in verify_prompt[1]  # the unlabelled request is not a claim
    assert "document being drafted" in verify_prompt[0]  # in drafting mode
    assert (
        "**Points d'attention**\n- Le brief demande une période d'essai de douze (12) mois. "
        "La période d'essai ne peut excéder six (6) mois (Loi n° 25-9001, art. 12 bis)."
    ) in record.answer
    assert record.answer.index("Points d'attention") < record.answer.index("Informations")
    ready = trace.steps[-1].detail
    assert ready["notes"] == [
        "Le brief demande une période d'essai de douze (12) mois. La période d'essai ne peut "
        "excéder six (6) mois (Loi n° 25-9001, art. 12 bis)."
    ]
    assert "Points d'attention" not in ready["document"]


async def test_a_notes_heading_without_notes_is_not_left_behind(retriever):
    llm = ScriptedLLM(
        PLAN, KEEP_ALL, requirements, draft_with_note, CLEAN, verdict(True, True, True, False)
    )
    record, _ = await solve(BRIEF, deps=deps(retriever, llm))
    assert "Points d'attention" not in record.answer
    assert "Article 4" in record.answer


def test_split_notes_finds_the_heading_in_any_markdown_form():
    for heading in ("**Points d'attention**", "## Points d'attention :", "Points d'attention"):
        body, notes = split_notes(f"# Contrat\n\nArticle 1.\n\n{heading}\n- Note. [S1]", NOTE)
        assert body == "# Contrat\n\nArticle 1." and notes == ["- Note. [S1]"]
    assert split_notes("# Contrat\n\nArticle 1.", NOTE) == ("# Contrat\n\nArticle 1.", [])


async def test_the_models_own_closing_rules_are_dropped(retriever):
    def drafted(system):
        return first_draft(system) + "\n\n---\n*\n"

    llm = ScriptedLLM(PLAN, KEEP_ALL, requirements, drafted, CLEAN, verdict(True, True, True))
    record, _ = await solve(BRIEF, deps=deps(retriever, llm))
    assert "\n*\n" not in record.answer and record.answer.count("---") == 1  # ours only


async def test_a_text_whose_scope_excludes_the_brief_is_left_out(retriever):
    """A decree for other parties found by the first search is dropped before the governing
    text is picked, and never reaches the checklist (issue #112)."""
    scope = json.dumps({"exclude": [{"key": "dex-25-9002", "reason": "autre secteur"}]})
    llm = ScriptedLLM(PLAN, scope, "pas de JSON")
    record, trace = await solve(BRIEF, deps=deps(retriever, llm))

    assert record.refused
    first, scoped = trace.steps[1], trace.steps[2]
    assert DEX3.passage_id in first.passages
    assert scoped.detail["excluded"] == [{"text_key": "dex-25-9002", "reason": "autre secteur"}]
    assert DEX3.passage_id not in scoped.passages
    assert "- dex-25-9002: " in llm.prompts[1][1]  # judged by title
    checklist_prompt = llm.prompts[2][0]
    assert "25-9002" not in checklist_prompt and "25-9001" in checklist_prompt


async def test_a_failed_scope_call_keeps_every_text(retriever):
    llm = ScriptedLLM(PLAN, "pas de JSON", "pas de JSON")
    _, trace = await solve(BRIEF, deps=deps(retriever, llm))
    first, scoped = trace.steps[1], trace.steps[2]
    assert scoped.passages == first.passages
    assert scoped.detail["error"] == "invalid_reply"


def test_rules_the_draft_does_not_cite_become_revision_problems():
    from workbench.agent.check import Requirement
    from workbench.agent.draft import uncited_problems

    requirements = [
        Requirement(1, "Essai de six mois au plus.", (1,)),  # cited
        Requirement(2, "Domicile insaisissable.", (2, 3)),
        Requirement(3, "Contrat écrit.", (4,)),  # not picked
        Requirement(4, "Sans source.", ()),
        Requirement(5, "Le prestataire déclare son chiffre d'affaires.", (4,), kind="duty"),
    ]
    draft = "L'essai dure six mois [S1]. Le prestataire est domicilié chez lui."
    problems = uncited_problems(requirements, draft, 4, lambda r: r.id != 3)
    assert len(problems) == 1
    issue, fix = problems[0]
    assert "Domicile insaisissable." in issue
    assert "[S2], [S3]" in fix


async def test_an_unjudged_rule_the_draft_does_not_cite_is_revised(retriever):
    """The self-check leaves requirement 4 (the register, never cited) out of its reply."""
    partial = check(*(finding(i, "satisfied", "C3") for i in (1, 2, 3)))
    llm = ScriptedLLM(PLAN, KEEP_ALL, requirements, first_draft, partial)
    llm.replies += [revision(llm), verdict(True, True, True, True)]
    record, trace = await solve(BRIEF, deps=deps(retriever, llm))
    revise = next(s for s in trace.steps if s.title.startswith("Revise"))
    assert revise.detail["problems"] == [
        "Rule not cited in the draft: Le registre du personnel est conservé 10 ans."
    ]
    assert "**Article 5 — Registre.**" in record.answer


async def test_the_brief_plan_runs_on_its_own_in_one_call(retriever):
    from workbench.agent.budget import Budget
    from workbench.agent.draft import plan_brief
    from workbench.legal.models import Trace

    trace = Trace(task_id="b01", task_kind="brief", language="fr", model="fake/model")
    llm = ScriptedLLM(PLAN)
    plan = await plan_brief(BRIEF.brief, BRIEF.instruction, deps(retriever, llm), Budget(trace, 1))

    assert len(llm.prompts) == 1
    assert plan.error is None
    assert plan.doc_type == "contrat de travail à durée déterminée"
    assert plan.parties == ["employeur", "salarié"]
    assert plan.facts == ["durée de 30 mois", "poste de cadre comptable"]
    assert plan.missing == ["nom de l'employeur", "date de début", "salaire"]
    assert len(plan.queries) == len(json.loads(CLASSIFY)["queries"])
    assert [s.kind for s in trace.steps] == ["plan"] and trace.steps[0].llm_calls == 1


async def test_a_failed_brief_plan_says_why_and_lists_nothing(retriever):
    from workbench.agent.budget import Budget
    from workbench.agent.draft import plan_brief
    from workbench.legal.models import Trace

    trace = Trace(task_id="b01", task_kind="brief", language="fr", model="fake/model")
    llm = ScriptedLLM("not json")
    plan = await plan_brief(BRIEF.brief, BRIEF.instruction, deps(retriever, llm), Budget(trace, 1))

    assert plan.error == "invalid_reply"
    assert plan.missing == [] and plan.queries == [] and plan.template.key == "generic"

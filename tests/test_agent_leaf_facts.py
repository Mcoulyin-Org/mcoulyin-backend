"""A scenario tree leaf: the path's facts and passages reach the Q&A, check and draft agents."""

import pytest

from tests import test_agent_check as checking
from tests import test_agent_draft as drafting
from tests.legal_helpers import make_passage_retriever, passage
from tests.test_agent_qa import REWRITE_FR, ScriptedLLM, label_of
from tests.test_agent_qa import deps as qa_deps
from tests.test_agent_verify import verdict
from workbench.agent import solve
from workbench.legal.models import Task

ART20 = passage("f2025090.loi-25-9001.art20.0")
FACTS = [{"question": "Le salarié fictif est-il cadre ?", "answer": "Oui, cadre"}]
FACT_LINE = "- Le salarié fictif est-il cadre ? → Oui, cadre"


@pytest.fixture
async def retriever(tmp_path):
    retriever = await make_passage_retriever(tmp_path)
    yield retriever
    await retriever.client.close()


def answer(system):
    return f"La période d'essai d'un cadre est de six (6) mois {label_of(system, 'six (6)')}."


QUESTION = Task(id="q01", question="Quelle est la durée de la période d'essai ?")


async def test_a_question_leaf_gets_the_facts_and_its_passages_first(retriever):
    llm = ScriptedLLM(REWRITE_FR, answer)
    record, trace = await solve(
        QUESTION, deps=qa_deps(retriever, llm), facts=FACTS, passages=[ART20.passage_id]
    )

    assert not record.refused
    rewrite_user = llm.prompts[0][1]
    assert "Le salarié fictif est-il cadre ? Oui, cadre" in rewrite_user
    answer_system, answer_user = llm.prompts[1]
    assert FACT_LINE in answer_user and "never a source of law" in answer_user
    assert FACT_LINE not in answer_system  # never among the passages
    search = trace.steps[1]
    assert search.detail["pinned"] == [ART20.passage_id]
    assert "1 passage(s) from the request pinned" in search.title
    assert search.passages[0] == ART20.passage_id
    assert ART20.passage_id not in record.passages  # pinned is context, not a citation


async def test_a_question_without_facts_is_unchanged(retriever):
    llm = ScriptedLLM(REWRITE_FR, answer)
    _, trace = await solve(QUESTION, deps=qa_deps(retriever, llm))

    assert "Facts established" not in llm.prompts[1][1]
    assert "(" not in llm.prompts[0][1].split("Question:", 1)[1]  # rewrite sees the question only
    assert trace.steps[1].detail["pinned"] == []


async def test_a_check_leaf_gets_the_facts_in_its_instruction_and_its_passages_first(retriever):
    satisfied = checking.check(*(checking.finding(i, "satisfied", "C2") for i in (1, 2, 3, 4)))
    llm = ScriptedLLM(checking.CLASSIFY, checking.requirements, satisfied)
    record, trace = await solve(
        checking.TASK,
        base_dir=checking.FILES_DIR,
        deps=checking.deps(retriever, llm),
        facts=FACTS,
        passages=[ART20.passage_id],
    )

    assert not record.refused
    assert all(FACT_LINE in user for _, user in llm.prompts)  # classify, checklist, check
    kinds = [s.kind for s in trace.steps]
    assert kinds == ["read", "plan", "search", "search", "search", "plan", "check", "answer"]
    pinned = trace.steps[4]
    assert pinned.title == "Pinned 1 passage(s) from the request"
    assert pinned.detail["pinned"] == [ART20.passage_id]
    assert pinned.passages[0] == ART20.passage_id


async def test_a_check_without_facts_is_unchanged(retriever):
    satisfied = checking.check(*(checking.finding(i, "satisfied", "C2") for i in (1, 2, 3, 4)))
    llm = ScriptedLLM(checking.CLASSIFY, checking.requirements, satisfied)
    _, trace = await solve(
        checking.TASK, base_dir=checking.FILES_DIR, deps=checking.deps(retriever, llm)
    )

    assert not any("Facts established" in user for _, user in llm.prompts)
    kinds = [s.kind for s in trace.steps]
    assert kinds == ["read", "plan", "search", "search", "plan", "check", "answer"]


def clean_draft_llm():
    return ScriptedLLM(
        drafting.PLAN,
        drafting.KEEP_ALL,
        checking.requirements,
        drafting.first_draft,
        drafting.CLEAN,
        verdict(True, True, True),
    )


async def test_a_draft_leaf_merges_the_facts_and_never_asks_for_them_again(retriever):
    llm = clean_draft_llm()
    facts = [*FACTS, {"question": "Quel salaire mensuel ?", "answer": "[montant fictif]"}]
    record, trace = await solve(
        drafting.BRIEF,
        deps=drafting.deps(retriever, llm),
        facts=facts,
        passages=[ART20.passage_id],
    )

    assert not record.refused
    plan_user = llm.prompts[0][1]
    assert FACT_LINE in plan_user and "Quel salaire mensuel ? → [montant fictif]" in plan_user
    assert "- nom de l'employeur\n- date de début" in record.answer
    assert "- salaire" not in record.answer  # answered along the path
    pinned = next(s for s in trace.steps if s.title.startswith("Pinned"))
    assert pinned.detail["pinned"] == [ART20.passage_id]
    draft_system, draft_user = llm.prompts[3]
    assert FACT_LINE in draft_user and FACT_LINE not in draft_system


async def test_a_draft_without_facts_is_unchanged(retriever):
    llm = clean_draft_llm()
    record, trace = await solve(drafting.BRIEF, deps=drafting.deps(retriever, llm))

    assert "**Informations à compléter**\n- nom de l'employeur\n- date de début\n- salaire" in (
        record.answer
    )
    assert not any(s.title.startswith("Pinned") for s in trace.steps)
    assert "Facts established" not in llm.prompts[0][1]

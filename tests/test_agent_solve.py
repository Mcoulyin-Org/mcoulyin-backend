"""agent.solve: one valid record and one trace per task, whatever happens inside an agent."""

import pytest

from workbench.agent import router as solve_module
from workbench.agent import solve, task_language
from workbench.legal.models import AnswerRecord, Task

TASKS = [
    Task(id="q01", question="Quelle est la durée maximale d'un contrat à durée déterminée ?"),
    Task(id="q02", question="ما هي المدة القصوى لعقد العمل محدد المدة؟"),
    Task(id="d01", document="files/d01.pdf", instruction="Vérifie ce contrat de travail."),
    Task(id="b01", brief="مؤسسة صغيرة للبرمجيات", instruction="اكتب نظاما داخليا لهذه المؤسسة"),
]


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
async def test_every_kind_gets_a_valid_record_and_a_trace(task):
    record, trace = await solve(task)
    assert AnswerRecord.model_validate(record.model_dump()) == record
    assert record.id == task.id
    assert record.answer
    assert trace.task_id == task.id
    assert trace.task_kind == task.kind
    assert trace.steps


@pytest.mark.parametrize(
    ("task", "language"),
    [(TASKS[0], "fr"), (TASKS[1], "ar"), (TASKS[2], "fr"), (TASKS[3], "ar")],
    ids=lambda v: getattr(v, "id", v),
)
def test_the_answer_language_follows_the_task(task, language):
    assert task_language(task) == language


@pytest.mark.parametrize(
    ("question", "language"),
    [
        ("Combien de membres compte la « لجنة الأخلاقيات والأدبيات » de l'agence ?", "fr"),
        ("Que signifie « خدمة مؤداة » ?", "fr"),
        ("من يرقم ويؤشر على « les registres et ordonnanciers » في الصيدليات؟", "ar"),
        ("كم عدد الشخصيات العلمية في « conseil scientifique » للوكالة؟", "ar"),
        ("ما هي المدة القصوى للـ CDD؟", "ar"),
        ("Art. 12 bis ?", "fr"),
        ("« المادة 5 »", "ar"),
        ('Que veut dire "التخصيص الخاص" ?', "fr"),
    ],
)
def test_a_quoted_term_in_the_other_language_does_not_switch_the_answer(question, language):
    assert task_language(Task(id="q", question=question)) == language


def test_english_tasks_are_answered_in_french():
    assert task_language(Task(id="q", question="What is the maximum length of a CDD?")) == "fr"


async def test_an_agent_crash_becomes_a_refusal_in_the_task_language(monkeypatch):
    async def boom(task, trace, base_dir, deps):
        raise RuntimeError("parser exploded")

    monkeypatch.setitem(solve_module.AGENTS, "question", boom)
    record, trace = await solve(TASKS[1])
    assert record.refused and record.citations == [] and record.passages == []
    assert record.answer == solve_module.REFUSAL_ERROR["ar"]
    assert trace.outcome == "error"
    assert trace.steps[-1].kind == "error"


async def test_a_record_for_the_wrong_task_is_replaced(monkeypatch):
    async def confused(task, trace, base_dir, deps):
        return AnswerRecord.refusal("someone-else", "…")

    monkeypatch.setitem(solve_module.AGENTS, "question", confused)
    record, trace = await solve(TASKS[0])
    assert record.id == "q01"
    assert trace.outcome == "error"


async def test_trace_totals_sum_the_steps(monkeypatch):
    async def two_calls(task, trace, base_dir, deps):
        trace.add("search", "Search", llm_calls=1)
        trace.add("answer", "Answer", llm_calls=1)
        return AnswerRecord.refusal(task.id, "…")

    monkeypatch.setitem(solve_module.AGENTS, "question", two_calls)
    _, trace = await solve(TASKS[0])
    assert trace.llm_calls == 2

"""Tests for the batch runner (PRD FR-8): schema safety, ordering, resume, watchdog, CLI."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path

from workbench.legal.models import AnswerRecord, Citation, Task, Trace
from workbench.runner import RunnerSettings, run_file

PASSAGE_ID = "f2020001.dex-19-379.art5.0"


def _write_tasks(path: Path, tasks: list[dict]) -> Path:
    path.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")
    return path


def _ok_pair(task: Task) -> tuple[AnswerRecord, Trace]:
    record = AnswerRecord(
        id=task.id,
        answer=f"Réponse pour {task.id} (Décret exécutif n° 19-379, art. 5).",
        refused=False,
        citations=[Citation(text="Décret exécutif n° 19-379", article="5")],
        passages=[PASSAGE_ID],
    )
    trace = Trace(
        task_id=task.id,
        task_kind=task.kind,
        language="fr",
        model="gemini/gemini-3.5-flash-lite",
        outcome="answered",
        llm_calls=2,
        prompt_tokens=300,
        completion_tokens=80,
        duration_ms=120,
    )
    trace.add("search", "Search corpus", passages=[PASSAGE_ID])
    trace.add("answer", "Built grounded answer", llm_calls=1)
    return record, trace


async def test_runner_passes_base_dir_orders_questions_first_and_preserves_output_order(
    tmp_path: Path,
):
    tasks_path = _write_tasks(
        tmp_path / "tasks.json",
        [
            {"id": "d01", "document": "files/d01.pdf", "instruction": "Vérifie ce contrat."},
            {"id": "q01", "question": "Quelle est la durée maximale ?"},
            {"id": "b01", "brief": "Contrat CDD", "instruction": "Rédige un CDD."},
            {"id": "q02", "question": "ما هي مدة فترة التجربة؟"},
        ],
    )
    output_path = tmp_path / "answers.json"

    seen_order: list[str] = []
    seen_base_dirs: list[Path | None] = []
    seen_doc_fields: list[str] = []

    async def solver(task: Task, *, base_dir: Path | None = None):
        seen_order.append(task.id)
        seen_base_dirs.append(base_dir)
        if task.document:
            seen_doc_fields.append(task.document)
        return _ok_pair(task)

    summary = await run_file(
        tasks_path,
        output_path,
        solver=solver,
        settings=RunnerSettings(workers=1, app_name="Custom Legal Name"),
    )

    assert summary.total == 4
    assert summary.answered == 4
    assert summary.refused == 0
    assert seen_order[:2] == ["q01", "q02"]
    assert seen_base_dirs == [tmp_path.resolve()] * 4
    assert seen_doc_fields == ["files/d01.pdf"]

    records = json.loads(output_path.read_text(encoding="utf-8"))
    assert [r["id"] for r in records] == ["d01", "q01", "b01", "q02"]
    assert all(AnswerRecord.model_validate(r) for r in records)

    trace_lines = summary.trace_path.read_text(encoding="utf-8").splitlines()
    assert len(trace_lines) == 4
    assert [Trace.model_validate_json(line).task_id for line in trace_lines] == [
        "d01",
        "q01",
        "b01",
        "q02",
    ]

    report_text = summary.report_path.read_text(encoding="utf-8")
    assert "# Custom Legal Name — Run Report" in report_text
    assert "`gemini/gemini-3.5-flash-lite`" in report_text
    assert "| Total LLM calls | 8 |" in report_text


async def test_runner_handles_malformed_tasks_and_solver_exceptions_without_crashing(
    tmp_path: Path,
):
    tasks_path = _write_tasks(
        tmp_path / "tasks.json",
        [
            {"id": "q_ok", "question": "Question valide ?"},
            {"id": "q_boom", "question": "ما هو القانون؟"},
            {"id": "bad_shape", "question": "x", "brief": "y"},
            {"id": "wrong_id", "question": "Mismatched id"},
        ],
    )
    output_path = tmp_path / "answers.json"

    def solver(task: Task):
        if task.id == "q_boom":
            raise RuntimeError("upstream network down")
        if task.id == "wrong_id":
            rec, tr = _ok_pair(task)
            return rec.model_copy(update={"id": "other"}), tr
        return _ok_pair(task)

    summary = await run_file(tasks_path, output_path, solver=solver)

    assert summary.total == 4
    assert summary.answered == 1
    assert summary.refused == 3

    records = [
        AnswerRecord.model_validate(r) for r in json.loads(output_path.read_text(encoding="utf-8"))
    ]
    by_id = {r.id: r for r in records}
    assert not by_id["q_ok"].refused
    assert by_id["q_boom"].refused and by_id["q_boom"].citations == []
    assert "تعذر" in by_id["q_boom"].answer
    assert by_id["bad_shape"].refused and by_id["bad_shape"].citations == []
    assert by_id["wrong_id"].refused and by_id["wrong_id"].citations == []


async def test_runner_resumes_from_checkpoint_and_ignores_truncated_tail(tmp_path: Path):
    tasks_path = _write_tasks(
        tmp_path / "tasks.json",
        [
            {"id": "q01", "question": "Question 1 ?"},
            {"id": "q02", "question": "Question 2 ?"},
            {"id": "q03", "question": "Question 3 ?"},
        ],
    )
    output_path = tmp_path / "answers.json"
    checkpoint_path = output_path.with_suffix(".checkpoint.jsonl")

    rec1, tr1 = _ok_pair(Task(id="q01", question="Question 1 ?"))
    checkpoint_path.write_text(
        json.dumps({"record": rec1.model_dump(mode="json"), "trace": tr1.model_dump(mode="json")})
        + "\n{corrupt partial line\n",
        encoding="utf-8",
    )

    called: list[str] = []

    async def solver(task: Task):
        called.append(task.id)
        return _ok_pair(task)

    summary = await run_file(tasks_path, output_path, solver=solver, resume=True)

    assert summary.resumed == 1
    assert summary.answered == 3
    assert sorted(called) == ["q02", "q03"]


async def test_deadline_watchdog_refuses_slow_tasks_and_keeps_output_valid(tmp_path: Path):
    tasks_path = _write_tasks(
        tmp_path / "tasks.json",
        [
            {"id": "q_fast", "question": "Rapide ?"},
            {"id": "q_slow", "question": "Très lente ?"},
        ],
    )
    output_path = tmp_path / "answers.json"

    async def solver(task: Task):
        if task.id == "q_slow":
            await asyncio.sleep(5.0)
        return _ok_pair(task)

    summary = await run_file(
        tasks_path,
        output_path,
        solver=solver,
        settings=RunnerSettings(workers=1, deadline_min=0.002),
    )

    assert summary.deadline_triggered is True
    assert summary.total == 2
    records = [
        AnswerRecord.model_validate(r) for r in json.loads(output_path.read_text(encoding="utf-8"))
    ]
    assert [r.id for r in records] == ["q_fast", "q_slow"]
    assert records[0].refused is False
    assert records[1].refused is True
    assert records[1].citations == []


def test_run_shell_script_uses_agent_solve_and_writes_valid_answers(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    tasks_path = _write_tasks(
        tmp_path / "samples.json",
        [
            {"id": "q01", "question": "Que dit la loi sur le CDD ?"},
            {"id": "q02", "question": "ما هي أحكام القانون رقم 23-12؟"},
        ],
    )
    answers_path = tmp_path / "answers.json"

    proc = subprocess.run(
        [str(repo_root / "run"), str(tasks_path), str(answers_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        # No models: every task is refused, with no LLM call even on a laptop with real ones
        env={**os.environ, "MODELS_DIR": str(tmp_path / "no-models")},
    )
    assert proc.returncode == 0, proc.stderr

    records = [
        AnswerRecord.model_validate(r) for r in json.loads(answers_path.read_text(encoding="utf-8"))
    ]
    assert len(records) == 2
    assert all(r.refused and r.citations == [] and r.passages == [] for r in records)
    assert records[0].answer
    assert "المهمة" in records[1].answer

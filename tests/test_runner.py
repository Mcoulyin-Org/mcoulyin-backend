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


def _fallback_pair(
    task: Task, reason: str = "Service temporairement indisponible."
) -> tuple[AnswerRecord, Trace]:
    record = AnswerRecord.refusal(task.id, reason)
    trace = Trace(
        task_id=task.id,
        task_kind=task.kind,
        language="fr",
        model="gemini/gemini-3.5-flash-lite",
        outcome="fallback",
        llm_calls=1,
        duration_ms=90_000,
    )
    trace.add("error", "LLM call timed out")
    return record, trace


def _refused_pair(task: Task) -> tuple[AnswerRecord, Trace]:
    record = AnswerRecord.refusal(task.id, "Aucun texte applicable trouvé.")
    trace = Trace(
        task_id=task.id,
        task_kind=task.kind,
        language="fr",
        model="gemini/gemini-3.5-flash-lite",
        outcome="refused",
        llm_calls=1,
        duration_ms=150,
    )
    trace.add("answer", "No supporting passage")
    return record, trace


async def test_runner_retries_only_fallbacks_once_and_replaces_only_recoveries(tmp_path: Path):
    tasks_path = _write_tasks(
        tmp_path / "tasks.json",
        [
            {"id": "q_ok", "question": "Question ok ?"},
            {"id": "q_refused", "question": "Question hors corpus ?"},
            {"id": "q_recover", "question": "Question lente qui réussit au 2e essai ?"},
            {"id": "q_still_fb", "question": "Question toujours indisponible ?"},
            {"id": "q_retry_boom", "question": "Question qui plante au 2e essai ?"},
        ],
    )
    output_path = tmp_path / "answers.json"
    calls: dict[str, int] = {}

    async def solver(task: Task):
        calls[task.id] = calls.get(task.id, 0) + 1
        attempt = calls[task.id]
        if task.id == "q_ok":
            return _ok_pair(task)
        if task.id == "q_refused":
            return _refused_pair(task)
        if task.id == "q_recover":
            return _fallback_pair(task) if attempt == 1 else _ok_pair(task)
        if task.id == "q_still_fb":
            return _fallback_pair(task, reason=f"Fallback attempt {attempt}")
        if task.id == "q_retry_boom":
            if attempt == 1:
                return _fallback_pair(task, reason="Initial fallback reason")
            raise RuntimeError("transient error on retry")
        raise AssertionError(f"unexpected task {task.id}")

    summary = await run_file(tasks_path, output_path, solver=solver)

    assert calls == {
        "q_ok": 1,
        "q_refused": 1,
        "q_recover": 2,
        "q_still_fb": 2,
        "q_retry_boom": 2,
    }
    assert summary.total == 5
    assert summary.answered == 2
    assert summary.refused == 3
    assert summary.retried_fallbacks == 3
    assert summary.recovered_fallbacks == 1

    records = {
        r["id"]: AnswerRecord.model_validate(r)
        for r in json.loads(output_path.read_text(encoding="utf-8"))
    }
    assert not records["q_recover"].refused
    assert records["q_still_fb"].refused
    assert records["q_still_fb"].answer == "Fallback attempt 1"
    assert records["q_retry_boom"].refused
    assert records["q_retry_boom"].answer == "Initial fallback reason"

    traces = {
        t.task_id: t
        for t in (
            Trace.model_validate_json(line)
            for line in summary.trace_path.read_text(encoding="utf-8").splitlines()
        )
    }
    assert traces["q_recover"].outcome == "answered"
    assert traces["q_still_fb"].outcome == "fallback"
    assert traces["q_retry_boom"].outcome == "fallback"

    report_text = summary.report_path.read_text(encoding="utf-8")
    assert "**Fallback retries:** 1/3 recovered" in report_text


async def test_runner_resume_retries_checkpointed_fallbacks_and_updates_checkpoint(tmp_path: Path):
    tasks_path = _write_tasks(
        tmp_path / "tasks.json",
        [
            {"id": "q_done", "question": "Déjà répondu ?"},
            {"id": "q_fb", "question": "Était en fallback dans le checkpoint ?"},
        ],
    )
    output_path = tmp_path / "answers.json"
    checkpoint_path = output_path.with_suffix(".checkpoint.jsonl")

    rec_done, tr_done = _ok_pair(Task(id="q_done", question="Déjà répondu ?"))
    rec_fb, tr_fb = _fallback_pair(
        Task(id="q_fb", question="Était en fallback dans le checkpoint ?")
    )
    checkpoint_path.write_text(
        "\n".join(
            json.dumps({"record": r.model_dump(mode="json"), "trace": t.model_dump(mode="json")})
            for r, t in ((rec_done, tr_done), (rec_fb, tr_fb))
        )
        + "\n",
        encoding="utf-8",
    )

    called_run1: list[str] = []

    async def solver_run1(task: Task):
        called_run1.append(task.id)
        return _ok_pair(task)

    s1 = await run_file(tasks_path, output_path, solver=solver_run1, resume=True)
    assert called_run1 == ["q_fb"]
    assert s1.resumed == 2
    assert s1.retried_fallbacks == 1
    assert s1.recovered_fallbacks == 1
    assert s1.answered == 2

    # A subsequent resume sees the recovered checkpoint entry and makes zero solver calls.
    called_run2: list[str] = []

    async def solver_run2(task: Task):
        called_run2.append(task.id)
        return _ok_pair(task)

    s2 = await run_file(tasks_path, output_path, solver=solver_run2, resume=True)
    assert called_run2 == []
    assert s2.retried_fallbacks == 0
    assert s2.answered == 2


async def test_runner_skips_fallback_retry_when_deadline_expired_or_disabled(tmp_path: Path):
    tasks_path = _write_tasks(
        tmp_path / "tasks.json",
        [{"id": "q_fb", "question": "Question lente ?"}],
    )
    output_path = tmp_path / "answers.json"

    # 1. Disabled via settings
    calls_disabled = 0

    async def solver_disabled(task: Task):
        nonlocal calls_disabled
        calls_disabled += 1
        return _fallback_pair(task)

    s_disabled = await run_file(
        tasks_path,
        output_path,
        solver=solver_disabled,
        settings=RunnerSettings(retry_fallbacks=False),
        resume=False,
    )
    assert calls_disabled == 1
    assert s_disabled.retried_fallbacks == 0

    # 2. Deadline already reached after main pass -> retry pass is skipped
    now = 0.0

    def fake_clock() -> float:
        return now

    calls_expired = 0

    async def solver_expired(task: Task):
        nonlocal calls_expired, now
        calls_expired += 1
        now = 120.0  # past the 1-minute deadline
        return _fallback_pair(task)

    s_expired = await run_file(
        tasks_path,
        output_path,
        solver=solver_expired,
        settings=RunnerSettings(deadline_min=1.0, retry_fallbacks=True),
        resume=False,
        clock=fake_clock,
    )
    assert calls_expired == 1
    assert s_expired.retried_fallbacks == 0
    assert s_expired.recovered_fallbacks == 0


async def test_runner_fallback_retry_preserves_original_on_deadline_timeout(tmp_path: Path):
    tasks_path = _write_tasks(
        tmp_path / "tasks.json",
        [
            {"id": "q_fb1", "question": "Première ?"},
            {"id": "q_fb2", "question": "Deuxième ?"},
        ],
    )
    output_path = tmp_path / "answers.json"
    calls: dict[str, int] = {}

    async def solver(task: Task):
        calls[task.id] = calls.get(task.id, 0) + 1
        if calls[task.id] == 1:
            return _fallback_pair(task, reason=f"Original fallback {task.id}")
        await asyncio.sleep(5.0)
        return _ok_pair(task)

    summary = await run_file(
        tasks_path,
        output_path,
        solver=solver,
        settings=RunnerSettings(workers=2, deadline_min=0.003, retry_fallbacks=True),
        resume=False,
    )

    assert summary.deadline_triggered is True
    assert summary.retried_fallbacks == 1
    assert summary.recovered_fallbacks == 0
    assert calls["q_fb1"] == 2
    assert calls["q_fb2"] == 1
    records = {
        r["id"]: AnswerRecord.model_validate(r)
        for r in json.loads(output_path.read_text(encoding="utf-8"))
    }
    assert records["q_fb1"].answer == "Original fallback q_fb1"
    assert records["q_fb2"].answer == "Original fallback q_fb2"


def test_cli_retry_fallback_flags(monkeypatch, tmp_path: Path):
    import workbench.runner.__main__ as run_main

    tasks = _write_tasks(tmp_path / "tasks.json", [])
    answers = tmp_path / "answers.json"
    seen_settings: list[RunnerSettings] = []

    async def fake_run_file(tasks_p, answers_p, *, settings, **kwargs):
        seen_settings.append(settings)
        return type(
            "S",
            (),
            {
                "output_path": answers_p,
                "total": 0,
                "answered": 0,
                "refused": 0,
                "resumed": 0,
                "retried_fallbacks": 0,
                "recovered_fallbacks": 0,
                "wall_s": 0.0,
            },
        )()

    monkeypatch.setattr(run_main, "run_file", fake_run_file)

    assert run_main.main([str(tasks), str(answers), "--no-bootstrap"]) == 0
    assert seen_settings[-1].retry_fallbacks is True

    assert run_main.main([str(tasks), str(answers), "--no-bootstrap", "--no-retry-fallback"]) == 0
    assert seen_settings[-1].retry_fallbacks is False

    monkeypatch.setenv("RUN_RETRY_FALLBACKS", "false")
    assert run_main.main([str(tasks), str(answers), "--no-bootstrap", "--retry-fallback"]) == 0
    assert seen_settings[-1].retry_fallbacks is True

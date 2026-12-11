"""Batch runner for tasks.json -> answers.json (PRD FR-8).

Guarantees:
- Calls ``workbench.agent.solve(task, base_dir=tasks_path.parent)`` by default.
- Every input task id appears once in input order, validated against AnswerRecord.
- Atomic writes (tmp + os.replace) after every finished task, with provisional refusals for
  unfinished tasks so even a hard crash leaves a parseable, schema-valid answers.json.
- Checkpoint/resume via <output>.checkpoint.jsonl so re-running skips already completed tasks.
- Deadline watchdog at RUN_DEADLINE_MIN (default 38 min) inside the 45-minute window.
- Questions run first; documents and briefs run concurrently up to RUN_WORKERS.
- Bounded single retry pass for tasks whose trace outcome is "fallback" when deadline permits.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import structlog
from pydantic import ValidationError

from workbench.agent import solve as default_solve
from workbench.legal.models import AnswerRecord, Language, Task, TaskKind, Trace
from workbench.runner.report import render_report
from workbench.runner.settings import RunnerSettings
from workbench.text.lang import detect_language

log = structlog.get_logger(__name__)

SolverResult = tuple[AnswerRecord, Trace]
Solver = Callable[..., SolverResult | Awaitable[SolverResult]]

_REFUSAL_TEXT: dict[Language, str] = {
    "fr": "Impossible de répondre à cette tâche à partir des textes disponibles.",
    "ar": "تعذر الإجابة على هذه المهمة استنادا إلى النصوص المتوفرة.",
}
_DEADLINE_TEXT: dict[Language, str] = {
    "fr": "Temps imparti dépassé pour le traitement de cette tâche.",
    "ar": "انتهى الوقت المخصص لمعالجة هذه المهمة.",
}
_INVALID_TASK_TEXT: dict[Language, str] = {
    "fr": "Format de tâche non pris en charge.",
    "ar": "تنسيق المهمة غير مدعوم.",
}


@dataclass(frozen=True)
class _Entry:
    index: int
    task_id: str
    task: Task | None
    language: Language
    kind: TaskKind
    parse_error: str | None = None


@dataclass(frozen=True)
class RunSummary:
    total: int
    answered: int
    refused: int
    resumed: int
    deadline_triggered: bool
    wall_s: float
    output_path: Path
    trace_path: Path
    report_path: Path
    retried_fallbacks: int = 0
    recovered_fallbacks: int = 0


def _raw_language(raw: dict[str, Any]) -> Language:
    sample = " ".join(
        str(raw.get(k) or "") for k in ("question", "instruction", "brief") if raw.get(k)
    ).strip()
    if not sample:
        return "fr"
    return "ar" if detect_language(sample) == "ar" else "fr"


def _load_entries(tasks_path: Path) -> list[_Entry]:
    raw_items = json.loads(tasks_path.read_text(encoding="utf-8"))
    if not isinstance(raw_items, list):
        raise ValueError("tasks file must contain a JSON list")
    entries: list[_Entry] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_items):
        if isinstance(item, dict):
            raw_id = item.get("id")
            task_id = (
                raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else f"invalid-{idx}"
            )
            lang = _raw_language(item)
            try:
                task = Task.model_validate(item)
                if task.id in seen_ids:
                    log.warning("duplicate_task_id_skipped", task_id=task.id, index=idx)
                    continue
                seen_ids.add(task.id)
                entries.append(_Entry(idx, task.id, task, lang, task.kind))
            except ValidationError as exc:
                if task_id in seen_ids:
                    continue
                seen_ids.add(task_id)
                entries.append(_Entry(idx, task_id, None, lang, "question", str(exc.errors()[0])))
        else:
            task_id = f"invalid-{idx}"
            if task_id not in seen_ids:
                seen_ids.add(task_id)
                entries.append(_Entry(idx, task_id, None, "fr", "question", "not a JSON object"))
    return entries


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_checkpoint(checkpoint_path: Path) -> dict[str, SolverResult]:
    """Load previously completed (record, trace) pairs; ignore truncated trailing lines."""
    if not checkpoint_path.is_file():
        return {}
    loaded: dict[str, SolverResult] = {}
    for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
            record = AnswerRecord.model_validate(payload["record"])
            trace = Trace.model_validate(payload["trace"])
        except (ValueError, KeyError, ValidationError):
            log.warning("checkpoint_line_ignored", path=str(checkpoint_path))
            continue
        loaded[record.id] = (record, trace)
    return loaded


def _append_checkpoint(checkpoint_path: Path, record: AnswerRecord, trace: Trace) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        {"record": record.model_dump(mode="json"), "trace": trace.model_dump(mode="json")},
        ensure_ascii=False,
    )
    with checkpoint_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _fallback_pair(
    entry: _Entry,
    *,
    reason: str,
    outcome: Literal["refused", "error"],
    step_title: str,
    model: str = "runner/watchdog",
    duration_ms: int = 0,
) -> SolverResult:
    record = AnswerRecord.refusal(entry.task_id, reason)
    trace = Trace(
        task_id=entry.task_id,
        task_kind=entry.kind,
        language=entry.language,
        model=model,
        outcome=outcome,
        duration_ms=duration_ms,
    )
    trace.add("error" if outcome == "error" else "answer", step_title)
    return record, trace


def _write_answers(output_path: Path, entries: list[_Entry], done: dict[str, SolverResult]) -> None:
    ordered: list[dict[str, Any]] = []
    for entry in entries:
        pair = done.get(entry.task_id)
        record = (
            pair[0]
            if pair is not None
            else AnswerRecord.refusal(entry.task_id, _DEADLINE_TEXT[entry.language])
        )
        ordered.append(record.model_dump(mode="json"))
    _atomic_write_text(output_path, json.dumps(ordered, ensure_ascii=False, indent=2) + "\n")


def _write_traces(trace_path: Path, entries: list[_Entry], done: dict[str, SolverResult]) -> None:
    lines: list[str] = []
    for entry in entries:
        pair = done.get(entry.task_id)
        if pair is None:
            _, trace = _fallback_pair(
                entry,
                reason=_DEADLINE_TEXT[entry.language],
                outcome="refused",
                step_title="Unfinished at shutdown",
            )
        else:
            trace = pair[1]
        lines.append(trace.model_dump_json())
    _atomic_write_text(trace_path, "\n".join(lines) + ("\n" if lines else ""))


def _accepts_base_dir(solver: Solver) -> bool:
    params = inspect.signature(solver).parameters
    return "base_dir" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


async def _invoke(solver: Solver, task: Task, base_dir: Path) -> SolverResult:
    kwargs: dict[str, Any] = {"base_dir": base_dir} if _accepts_base_dir(solver) else {}
    if inspect.iscoroutinefunction(solver):
        result = await solver(task, **kwargs)
    else:
        raw = await asyncio.to_thread(solver, task, **kwargs)
        result = await raw if inspect.isawaitable(raw) else raw
    record, trace = result
    record = AnswerRecord.model_validate(record.model_dump())
    trace = Trace.model_validate(trace.model_dump())
    if record.id != task.id:
        raise ValueError(f"solver returned id {record.id!r} for task {task.id!r}")
    return record, trace


async def run_file(
    tasks_path: Path,
    output_path: Path,
    *,
    solver: Solver | None = None,
    settings: RunnerSettings | None = None,
    resume: bool = True,
    report_path: Path | None = None,
    call_counts: Mapping[str, int] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> RunSummary:
    """Execute all tasks in ``tasks_path`` and atomically write ``output_path``."""
    cfg = settings or RunnerSettings()
    active_solver: Solver = solver or default_solve
    base_dir = tasks_path.parent.resolve()
    trace_path = output_path.with_suffix(".trace.jsonl")
    checkpoint_path = output_path.with_suffix(".checkpoint.jsonl")
    final_report_path = report_path or (output_path.parent / "run_report.md")

    started = clock()
    deadline = started + cfg.deadline_min * 60.0
    entries = _load_entries(tasks_path)
    done: dict[str, SolverResult] = {}
    resumed_count = 0
    retried_fallbacks = 0
    recovered_fallbacks = 0
    deadline_triggered = False

    if resume:
        prior = _load_checkpoint(checkpoint_path)
        for entry in entries:
            if entry.task_id in prior:
                done[entry.task_id] = prior[entry.task_id]
                resumed_count += 1
    elif checkpoint_path.is_file():
        checkpoint_path.unlink()

    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(cfg.workers)

    async def persist(entry: _Entry, pair: SolverResult, *, checkpoint: bool = True) -> None:
        async with write_lock:
            done[entry.task_id] = pair
            if checkpoint:
                _append_checkpoint(checkpoint_path, pair[0], pair[1])
            _write_answers(output_path, entries, done)

    async def handle_entry(entry: _Entry) -> None:
        nonlocal deadline_triggered
        if entry.task is None:
            pair = _fallback_pair(
                entry,
                reason=_INVALID_TASK_TEXT[entry.language],
                outcome="error",
                step_title=f"Malformed task: {entry.parse_error}",
                model="runner/validator",
            )
            await persist(entry, pair)
            return

        async with sem:
            remaining = deadline - clock()
            if remaining <= 0:
                deadline_triggered = True
                pair = _fallback_pair(
                    entry,
                    reason=_DEADLINE_TEXT[entry.language],
                    outcome="refused",
                    step_title="Deadline watchdog skipped task",
                )
                await persist(entry, pair, checkpoint=False)
                return

            task_start = clock()
            try:
                pair = await asyncio.wait_for(
                    _invoke(active_solver, entry.task, base_dir), timeout=remaining
                )
            except TimeoutError:
                deadline_triggered = True
                elapsed_ms = int((clock() - task_start) * 1000)
                log.warning("runner_task_deadline", task_id=entry.task_id, duration_ms=elapsed_ms)
                pair = _fallback_pair(
                    entry,
                    reason=_DEADLINE_TEXT[entry.language],
                    outcome="refused",
                    step_title="Deadline watchdog aborted task",
                    duration_ms=elapsed_ms,
                )
                await persist(entry, pair, checkpoint=False)
                return
            except Exception as exc:
                elapsed_ms = int((clock() - task_start) * 1000)
                log.warning(
                    "runner_task_failed",
                    task_id=entry.task_id,
                    error_type=type(exc).__name__,
                    duration_ms=elapsed_ms,
                )
                pair = _fallback_pair(
                    entry,
                    reason=_REFUSAL_TEXT[entry.language],
                    outcome="error",
                    step_title=f"Solver error: {type(exc).__name__}",
                    model="runner/fallback",
                    duration_ms=elapsed_ms,
                )
                await persist(entry, pair)
                return

            elapsed_ms = int((clock() - task_start) * 1000)
            log.info(
                "runner_task_done",
                task_id=entry.task_id,
                task_kind=entry.kind,
                refused=pair[0].refused,
                outcome=pair[1].outcome,
                llm_calls=pair[1].llm_calls,
                duration_ms=elapsed_ms,
            )
            await persist(entry, pair)

    pending = [e for e in entries if e.task_id not in done]
    questions = [e for e in pending if e.kind == "question"]
    heavier = [e for e in pending if e.kind != "question"]

    try:
        _write_answers(output_path, entries, done)
        if questions:
            await asyncio.gather(*(handle_entry(e) for e in questions))
        if heavier:
            await asyncio.gather(*(handle_entry(e) for e in heavier))

        if cfg.retry_fallbacks:
            fallback_entries = [
                e
                for e in entries
                if e.task is not None
                and e.task_id in done
                and done[e.task_id][1].outcome == "fallback"
            ]
            if fallback_entries:
                retry_ordered = [e for e in fallback_entries if e.kind == "question"] + [
                    e for e in fallback_entries if e.kind != "question"
                ]
                remaining = deadline - clock()
                if remaining <= 0:
                    log.info(
                        "runner_fallback_retry_skipped_deadline",
                        skipped=len(retry_ordered),
                    )
                else:
                    log.info(
                        "runner_fallback_retry_start",
                        count=len(retry_ordered),
                        remaining_s=round(remaining, 1),
                    )
                    for idx, entry in enumerate(retry_ordered):
                        remaining = deadline - clock()
                        if remaining <= 0:
                            log.info(
                                "runner_fallback_retry_skipped_deadline",
                                skipped=len(retry_ordered) - idx,
                            )
                            break
                        assert entry.task is not None
                        retried_fallbacks += 1
                        task_start = clock()
                        try:
                            new_pair = await asyncio.wait_for(
                                _invoke(active_solver, entry.task, base_dir), timeout=remaining
                            )
                        except TimeoutError:
                            deadline_triggered = True
                            elapsed_ms = int((clock() - task_start) * 1000)
                            log.warning(
                                "runner_fallback_retry_deadline",
                                task_id=entry.task_id,
                                duration_ms=elapsed_ms,
                            )
                            break
                        except Exception as exc:
                            elapsed_ms = int((clock() - task_start) * 1000)
                            log.warning(
                                "runner_fallback_retry_failed",
                                task_id=entry.task_id,
                                error_type=type(exc).__name__,
                                duration_ms=elapsed_ms,
                            )
                            continue

                        elapsed_ms = int((clock() - task_start) * 1000)
                        replaced = new_pair[1].outcome not in ("fallback", "error")
                        log.info(
                            "runner_fallback_retry_done",
                            task_id=entry.task_id,
                            task_kind=entry.kind,
                            replaced=replaced,
                            refused=new_pair[0].refused,
                            outcome=new_pair[1].outcome,
                            llm_calls=new_pair[1].llm_calls,
                            duration_ms=elapsed_ms,
                        )
                        if replaced:
                            recovered_fallbacks += 1
                            await persist(entry, new_pair)
    finally:
        _write_answers(output_path, entries, done)
        _write_traces(trace_path, entries, done)
        final_records = [
            done[e.task_id][0]
            if e.task_id in done
            else AnswerRecord.refusal(e.task_id, _DEADLINE_TEXT[e.language])
            for e in entries
        ]
        final_traces = [
            done[e.task_id][1]
            if e.task_id in done
            else _fallback_pair(
                e,
                reason=_DEADLINE_TEXT[e.language],
                outcome="refused",
                step_title="Unfinished at shutdown",
            )[1]
            for e in entries
        ]
        wall_s = max(0.0, clock() - started)
        report_md = render_report(
            app_name=cfg.app_name,
            tasks_path=str(tasks_path),
            output_path=str(output_path),
            records=final_records,
            traces=final_traces,
            wall_s=wall_s,
            resumed_count=resumed_count,
            deadline_triggered=deadline_triggered,
            call_counts=call_counts,
            retried_fallbacks=retried_fallbacks,
            recovered_fallbacks=recovered_fallbacks,
        )
        _atomic_write_text(final_report_path, report_md)

    refused = sum(1 for r in final_records if r.refused)
    return RunSummary(
        total=len(final_records),
        answered=len(final_records) - refused,
        refused=refused,
        resumed=resumed_count,
        deadline_triggered=deadline_triggered,
        wall_s=wall_s,
        output_path=output_path,
        trace_path=trace_path,
        report_path=final_report_path,
        retried_fallbacks=retried_fallbacks,
        recovered_fallbacks=recovered_fallbacks,
    )

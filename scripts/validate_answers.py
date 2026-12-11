"""Validate an answers.json file against the brief's exact contract (PRD §4.2, FR-8).

Usage:
    uv run python scripts/validate_answers.py answers.json
    uv run python scripts/validate_answers.py answers.json --tasks samples.json
    uv run python scripts/validate_answers.py answers.json --tasks samples.json \\
        --passages data/passages
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from workbench.legal.models import AnswerRecord


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    total: int = 0
    answered: int = 0
    refused: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def _load_passage_ids(path: Path) -> set[str]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    ids: set[str] = set()
    for jsonl in files:
        for line in jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pid = row.get("passage_id")
            if isinstance(pid, str):
                ids.add(pid)
    return ids


def validate_answers_file(
    answers_path: Path,
    *,
    tasks_path: Path | None = None,
    passages_path: Path | None = None,
) -> ValidationReport:
    """Return every schema, ID, and passage-existence error found in ``answers_path``."""
    report = ValidationReport()
    if not answers_path.is_file():
        report.errors.append(f"file not found: {answers_path}")
        return report

    try:
        raw = json.loads(answers_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        report.errors.append(f"invalid JSON: {exc}")
        return report

    if not isinstance(raw, list):
        report.errors.append(f"top-level JSON must be a list, got {type(raw).__name__}")
        return report

    known_passages = _load_passage_ids(passages_path) if passages_path is not None else None
    seen_ids: set[str] = set()
    actual_ids: list[str] = []

    for idx, item in enumerate(raw):
        try:
            record = AnswerRecord.model_validate(item)
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first["loc"])
            report.errors.append(f"record[{idx}] invalid ({loc}): {first['msg']}")
            continue

        report.total += 1
        if record.refused:
            report.refused += 1
        else:
            report.answered += 1
            if not record.answer.strip():
                report.errors.append(f"record[{idx}] ({record.id}): non-refused answer is empty")
            if not record.citations or not record.passages:
                report.warnings.append(
                    f"record[{idx}] ({record.id}): non-refused answer lacks citations or passages"
                )

        if record.id in seen_ids:
            report.errors.append(f"duplicate task id: {record.id!r}")
        else:
            seen_ids.add(record.id)
            actual_ids.append(record.id)

        if known_passages is not None:
            missing = [pid for pid in record.passages if pid not in known_passages]
            if missing:
                report.errors.append(f"record[{idx}] ({record.id}): unknown passage IDs {missing}")

    if tasks_path is not None:
        if not tasks_path.is_file():
            report.errors.append(f"tasks file not found: {tasks_path}")
        else:
            tasks_raw = json.loads(tasks_path.read_text(encoding="utf-8"))
            if not isinstance(tasks_raw, list):
                report.errors.append("tasks file must contain a JSON list")
            else:
                expected_ids = [
                    t["id"].strip()
                    for t in tasks_raw
                    if isinstance(t, dict) and isinstance(t.get("id"), str) and t["id"].strip()
                ]
                expected_set = set(expected_ids)
                missing_ids = [tid for tid in expected_ids if tid not in seen_ids]
                extra_ids = [tid for tid in actual_ids if tid not in expected_set]
                if missing_ids:
                    report.errors.append(f"missing task IDs: {missing_ids}")
                if extra_ids:
                    report.errors.append(f"unexpected task IDs: {extra_ids}")
                if not missing_ids and not extra_ids and actual_ids != expected_ids:
                    report.warnings.append("answers are not in the exact input task order")

    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate answers.json against the brief schema.")
    parser.add_argument("answers", type=Path, help="Path to answers.json")
    parser.add_argument("--tasks", type=Path, default=None, help="Optional tasks.json to match IDs")
    parser.add_argument(
        "--passages",
        type=Path,
        default=None,
        help="Optional passages JSONL file or directory to verify passage IDs exist",
    )
    args = parser.parse_args(argv)
    report = validate_answers_file(args.answers, tasks_path=args.tasks, passages_path=args.passages)

    for warning in report.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    for error in report.errors:
        print(f"ERROR: {error}", file=sys.stderr)

    status = "VALID" if report.ok else "INVALID"
    print(
        f"{status}: {args.answers} "
        f"({report.total} records: {report.answered} answered, {report.refused} refused, "
        f"{len(report.errors)} errors, {len(report.warnings)} warnings)"
    )
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())

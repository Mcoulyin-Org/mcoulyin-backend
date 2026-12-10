"""Tests for scripts/validate_answers.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.validate_answers import main, validate_answers_file

PID = "f2020001.dex-19-379.art5.0"


def _write_json(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_valid_answers_with_tasks_and_passages(tmp_path: Path):
    tasks = _write_json(
        tmp_path / "tasks.json",
        [{"id": "q01", "question": "?"}, {"id": "q02", "question": "?"}],
    )
    answers = _write_json(
        tmp_path / "answers.json",
        [
            {
                "id": "q01",
                "answer": "Réponse (Décret exécutif n° 19-379, art. 5).",
                "refused": False,
                "citations": [{"text": "Décret exécutif n° 19-379", "article": "5"}],
                "passages": [PID],
            },
            {
                "id": "q02",
                "answer": "Hors champ.",
                "refused": True,
                "citations": [],
                "passages": [],
            },
        ],
    )
    passages_dir = tmp_path / "passages"
    passages_dir.mkdir()
    (passages_dir / "F2020001.jsonl").write_text(
        json.dumps({"passage_id": PID}) + "\n", encoding="utf-8"
    )

    report = validate_answers_file(answers, tasks_path=tasks, passages_path=passages_dir)
    assert report.ok
    assert report.total == 2
    assert report.answered == 1
    assert report.refused == 1
    assert main([str(answers), "--tasks", str(tasks), "--passages", str(passages_dir)]) == 0


def test_rejects_refused_with_citations_duplicate_ids_and_unknown_passages(tmp_path: Path):
    tasks = _write_json(
        tmp_path / "tasks.json",
        [{"id": "q01", "question": "?"}, {"id": "q02", "question": "?"}],
    )
    answers = _write_json(
        tmp_path / "answers.json",
        [
            {
                "id": "q01",
                "answer": "ok",
                "refused": False,
                "citations": [{"text": "Loi n° 23-12", "article": "1"}],
                "passages": ["f2023001.loi-23-12.art1.0"],
            },
            {
                "id": "q01",
                "answer": "dup",
                "refused": True,
                "citations": [],
                "passages": [],
            },
            {
                "id": "q03",
                "answer": "bad",
                "refused": True,
                "citations": [{"text": "Loi n° 23-12", "article": "1"}],
                "passages": [],
            },
        ],
    )
    passages = tmp_path / "p.jsonl"
    passages.write_text(json.dumps({"passage_id": PID}) + "\n", encoding="utf-8")

    report = validate_answers_file(answers, tasks_path=tasks, passages_path=passages)
    assert not report.ok
    joined = "\n".join(report.errors)
    assert "duplicate task id" in joined
    assert "unknown passage IDs" in joined
    assert "missing task IDs" in joined
    assert "record[2] invalid" in joined
    assert main([str(answers), "--tasks", str(tasks)]) == 1


def test_rejects_unparseable_json(tmp_path: Path):
    bad = tmp_path / "answers.json"
    bad.write_text("{not json", encoding="utf-8")
    report = validate_answers_file(bad)
    assert not report.ok
    assert "invalid JSON" in report.errors[0]

"""The shared contracts (PRD §4): the answer file stays valid, passage IDs stay consistent."""

import json
from datetime import date

import pytest
from pydantic import ValidationError

from workbench.legal.models import (
    AnswerRecord,
    Citation,
    Passage,
    Task,
    Trace,
    article_key,
    joradp_url,
    make_passage_id,
)

# Décret exécutif n° 19-379, art. 5, JO n° 01 of 2020, page 8 (checked by hand in the PDF).
PASSAGE = {
    "passage_id": "f2020001.dex-19-379.art5.0",
    "text": "Art. 5. — Le pharmacien directeur technique et le pharmacien assistant …",
    "embed_text": "Décret exécutif n° 19-379 > Chapitre 1 > Art. 5\nLe pharmacien directeur …",
    "language": "fr",
    "edition": "F",
    "issue_year": 2020,
    "issue_number": 1,
    "issue_date": "2020-01-05",
    "text_type": "decret_executif",
    "text_number": "19-379",
    "text_date": "2019-12-31",
    "text_key": "dex-19-379",
    "text_title": "Décret exécutif n° 19-379 du 31 décembre 2019 fixant les modalités …",
    "citation_text": "Décret exécutif n° 19-379",
    "article": "5",
    "article_label": "Art. 5",
    "part": 0,
    "part_count": 1,
    "section_path": [],
    "page_start": 8,
    "page_end": 8,
    "pdf_file": "F2020001.pdf",
    "source_url": "https://www.joradp.dz/FTP/JO-FRANCAIS/2020/F2020001.pdf#page=8",
    "pdf_sha256": "0" * 64,
    "twin_id": "a2020001.dex-19-379.art5.0",
    "extraction": "text",
    "token_count": 212,
    "chunker_version": 1,
}


def test_a_real_passage_validates_and_round_trips_through_json():
    passage = Passage.model_validate(PASSAGE)
    assert passage.issue_date == date(2020, 1, 5)
    again = Passage.model_validate_json(passage.model_dump_json())
    assert again == passage


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("passage_id", "F2020001.dex-19-379.art5.0"),  # uppercase edition
        ("passage_id", "f2020002.dex-19-379.art5.0"),  # wrong issue
        ("passage_id", "f2020001.dex-19-379.art6.0"),  # wrong article
        ("passage_id", "f2020001.dex-19-379.art5.1"),  # wrong part
        ("language", "ar"),  # French edition
        ("text_key", "dp-19-379"),  # type code mismatch
        ("text_number", "٣٧٩-١٩"),  # Arabic-Indic digits, reversed
        ("page_end", 7),
        ("issue_year", 2019),  # outside the window
        ("part", 1),  # part must be < part_count
    ],
)
def test_inconsistent_passages_are_rejected(field, value):
    with pytest.raises(ValidationError):
        Passage.model_validate({**PASSAGE, field: value})


def test_unknown_passage_fields_are_rejected():
    with pytest.raises(ValidationError):
        Passage.model_validate({**PASSAGE, "article_no": "5"})


@pytest.mark.parametrize(
    ("article", "key"), [("5", "art5"), ("5 bis", "art5bis"), ("1", "art1"), (None, "pre")]
)
def test_article_key(article, key):
    assert article_key(article) == key


def test_make_passage_id_and_duplicates():
    assert make_passage_id("F", 2020, 1, "dex-19-379", "art5") == "f2020001.dex-19-379.art5.0"
    assert (
        make_passage_id("A", 2023, 42, "rect-20230315-1", "body", duplicate=2)
        == "a2023042.rect-20230315-1~2.body.0"
    )
    with pytest.raises(ValueError):
        make_passage_id("F", 2020, 1, "Not A Key", "art5")


def test_joradp_url_points_at_the_page():
    assert joradp_url("A", 2020, 1, 3) == (
        "https://www.joradp.dz/FTP/JO-ARABE/2020/A2020001.pdf#page=3"
    )


@pytest.mark.parametrize(
    ("raw", "kind"),
    [
        ({"id": "q01", "question": "Quelle est la durée ?"}, "question"),
        ({"id": "d01", "document": "files/d01.pdf", "instruction": "Vérifie"}, "document"),
        ({"id": "b01", "brief": "Un CDD de 6 mois", "instruction": "Rédige"}, "brief"),
        ({"id": "q02", "question": "?", "unexpected": 1}, "question"),  # extra keys ignored
    ],
)
def test_task_kinds(raw, kind):
    assert Task.model_validate(raw).kind == kind


@pytest.mark.parametrize(
    "raw",
    [{"id": "x"}, {"id": "x", "question": "?", "brief": "…"}, {"question": "?"}],
)
def test_malformed_tasks_fail_validation(raw):
    with pytest.raises(ValidationError):
        Task.model_validate(raw)


def test_answer_record_dumps_exactly_the_brief_keys():
    record = AnswerRecord(
        id="q01",
        answer="… (Décret exécutif n° 19-379, art. 5)",
        refused=False,
        citations=[Citation(text="Décret exécutif n° 19-379", article="5")],
        passages=["f2020001.dex-19-379.art5.0"],
    )
    data = json.loads(record.model_dump_json())
    assert list(data) == ["id", "answer", "refused", "citations", "passages"]
    assert data["citations"] == [{"text": "Décret exécutif n° 19-379", "article": "5"}]


def test_refusals_carry_no_citations_or_passages():
    assert AnswerRecord.refusal("q01", "Hors du champ.").citations == []
    with pytest.raises(ValidationError):
        AnswerRecord(
            id="q01",
            answer="…",
            refused=True,
            citations=[Citation(text="Loi n° 23-12", article="1")],
            passages=[],
        )


@pytest.mark.parametrize(
    "passages",
    [["f2020001.dex-19-379.art5.0", "f2020001.dex-19-379.art5.0"], ["chunk-17"]],
)
def test_answer_passages_are_unique_passage_ids(passages):
    with pytest.raises(ValidationError):
        AnswerRecord(id="q01", answer="…", refused=False, citations=[], passages=passages)


def test_answer_record_rejects_extra_keys():
    with pytest.raises(ValidationError):
        AnswerRecord.model_validate(
            {"id": "q01", "answer": "", "refused": True, "citations": [], "passages": [], "x": 1}
        )


def test_trace_numbers_its_steps():
    trace = Trace(task_id="d01", task_kind="document", language="fr", model="ollama/qwen3:8b")
    trace.add("plan", "Contrat de travail: droit du travail")
    step = trace.add("search", "Search: période d'essai", passages=["f2020001.dex-19-379.art5.0"])
    assert [s.index for s in trace.steps] == [0, 1]
    assert step.passages == ["f2020001.dex-19-379.art5.0"]
    assert Trace.model_validate_json(trace.model_dump_json()) == trace

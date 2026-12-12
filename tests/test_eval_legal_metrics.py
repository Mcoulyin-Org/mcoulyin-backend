"""Unit tests for eval/legal schemas, metrics (A–F), and cached LLM judge."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from eval.legal import metrics as m
from eval.legal.judge import LegalJudge
from eval.legal.schemas import (
    BriefLabel,
    DefectLabel,
    DocLabel,
    GoldArticle,
    ObligationLabel,
    QALabel,
    split_of,
    write_tasks_file,
)
from workbench.legal.models import AnswerRecord, Citation


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Art. 1er", "1"),
        ("Article premier", "1"),
        ("المادة الأولى", "1"),
        ("المادة 5", "5"),
        ("Art. 12 bis", "12 bis"),
        ("المادة 12 مكرر", "12 bis"),
        ("٥", "5"),
    ],
)
def test_canonical_article_normalizes_fr_and_ar(raw: str, expected: str):
    assert m.canonical_article(raw) == expected


def test_retrieval_metrics_single_and_multi_article():
    ranked = [
        ("loi-25-9001", "1"),
        ("loi-25-9001", "5"),
        ("dex-25-9002", "3"),
        ("arr-20251113-1", "2"),
    ]
    relevant = {("loi-25-9001", "5"), ("dex-25-9002", "3")}
    assert m.hit_at_k(ranked, relevant, 5) == 1.0
    assert m.recall_at_k(ranked, relevant, 2) == 0.5
    assert m.recall_at_k(ranked, relevant, 5) == 1.0
    assert m.precision_at_k(ranked, relevant, 4) == 0.5
    assert m.mrr_at_k(ranked, relevant, 10) == 0.5
    # AP@5: hit at rank 2 (1/2) and rank 3 (2/3) -> (0.5 + 0.6667) / 2
    assert m.ap_at_k(ranked, relevant, 5) == pytest.approx((0.5 + 2 / 3) / 2)

    grades = {("dex-25-9002", "3"): 3, ("loi-25-9001", "5"): 2}
    # DCG = 3/log2(3) + 7/log2(4); IDCG = 7/log2(2) + 3/log2(3)
    assert m.ndcg_at_k(ranked, grades, 5) == pytest.approx(0.6064, abs=1e-4)


def test_retrieval_metrics_collapse_fr_ar_twins_and_stay_bounded():
    # Both FR and AR twins (plus a split part) of the same article appear in top ranks.
    ranked_with_twins = [
        ("dex-23-50", "4"),
        ("dex-23-50", "4"),
        ("loi-25-9001", "1"),
        ("loi-25-9001", "1"),
        ("dex-25-9002", "3"),
    ]
    relevant = {("dex-23-50", "4")}
    grades = {("dex-23-50", "4"): 2}

    assert m.dedup_ranked(ranked_with_twins) == [
        ("dex-23-50", "4"),
        ("loi-25-9001", "1"),
        ("dex-25-9002", "3"),
    ]
    assert m.ap_at_k(ranked_with_twins, relevant, 10) == 1.0
    assert m.ndcg_at_k(ranked_with_twins, grades, 10) == 1.0
    assert m.precision_at_k(ranked_with_twins, relevant, 2) == 0.5
    assert m.mrr_at_k(ranked_with_twins, {("dex-25-9002", "3")}, 10) == pytest.approx(1 / 3)


def test_alce_citation_metrics_penalize_padding_and_uncited_claims():
    padded = [
        m.ClaimAttribution(
            cited_passages=("p1", "p2", "p3", "p4"),
            entailed_by_cited=True,
            supporting_passages=("p1",),
        ),
        m.ClaimAttribution(cited_passages=(), entailed_by_cited=False),
    ]
    scores = m.alce_citation_metrics(padded)
    assert scores["citation_recall"] == 0.5
    assert scores["citation_precision"] == 0.25
    assert scores["citation_f1"] == pytest.approx(1 / 3, abs=1e-4)


def test_passage_integrity_and_key_citation_metrics():
    pid = "f2025090.loi-25-9001.art12bis.0"
    rec = AnswerRecord(
        id="q01",
        answer="Six mois (Loi n° 25-9001, art. 12 bis).",
        refused=False,
        citations=[Citation(text="Loi n° 25-9001", article="12 bis")],
        passages=[pid],
    )
    ok, reason = m.passage_integrity(rec, {pid})
    assert ok and reason == ""
    assert not m.passage_integrity(rec, set())[0]

    cm = m.citation_key_metrics([pid], {("loi-25-9001", "12 bis")})
    assert cm["exact_match"] is True
    assert cm["f1"] == 1.0


def test_an_also_article_counts_as_finding_the_item():
    defect = DefectLabel.model_validate(
        {
            "defect_id": "d1",
            "category": "contradicted",
            "text_key": "loi-25-9001",
            "article": "12",
            "description": "Fictional defect.",
            "also": [{"text_key": "dex-25-9002", "article": "3"}],
        }
    )
    keys = [
        {m.match_key(defect.text_key, defect.article)}
        | {m.match_key(a.text_key, a.article) for a in defect.also},
        {("loi-25-9001", "14")},
    ]
    assert m.item_key_recall(["f2025090.dex-25-9002.art3.0"], keys) == 0.5
    assert m.item_key_recall(["f2025090.loi-25-9001.art12.0"], keys) == 0.5
    assert m.item_key_recall(["f2025090.loi-25-9001.art13.0"], keys) == 0.0
    assert m.item_key_recall([], []) == 0.0
    with pytest.raises(ValueError):
        DefectLabel.model_validate({**defect.model_dump(), "also": [{"text_key": "x"}]})


def test_gold_match_refusals_and_bilingual_checks():
    ok, missing = m.gold_match(
        "La durée est de 36 mois et le montant de 402 500 DA.", ["36", "402,500"]
    )
    assert ok and missing == []
    assert m.must_not_hits("La durée est de 24 mois.", ["24 mois"]) == ["24 mois"]

    ref = m.refusal_metrics([False, False, True], [True, True, False])
    assert ref["false_refusal_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert ref["refusal_recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert ref["false_answer_rate"] == pytest.approx(1 / 3, abs=1e-4)

    assert m.answer_language_match("المدة القصوى هي 36 شهرا (القانون رقم 25-9001، المادة 5).", "ar")
    assert m.script_purity("المدة القصوى هي ستة أشهر (Loi n° 25-9001, art. 5).", "ar") == 1.0
    assert m.citation_language_match([Citation(text="القانون رقم 25-9001", article="5")], "ar")
    assert not m.citation_language_match([Citation(text="Loi n° 25-9001", article="5")], "ar")
    assert m.parity_gap(0.85, 0.72) == 0.13


@pytest.mark.parametrize("answer", ["dans la limite de 30 % des postes", "30\u202f%", "30%"])
def test_gold_match_ignores_the_space_before_a_percent_sign(answer):
    assert m.gold_match(answer, ["30%"]) == (True, [])
    assert m.gold_match(answer, ["30 %"]) == (True, [])
    assert m.gold_match(answer, ["40%"])[0] is False


def test_contractnli_per_class_and_factscore_length_penalty():
    prf = m.per_class_prf(
        ["satisfied", "contradicted", "missing", "contradicted"],
        ["satisfied", "contradicted", "satisfied", "missing"],
    )
    assert prf["satisfied"]["recall"] == 1.0
    assert prf["contradicted"]["recall"] == 0.5
    assert prf["contradicted"]["f2"] < prf["contradicted"]["precision"]

    short = m.factscore([True, True, True], gamma=10)
    full = m.factscore([True] * 10, gamma=10)
    assert short["raw"] == 1.0 and short["penalized"] < 0.2
    assert full["penalized"] == 1.0

    hygiene = m.placeholder_hygiene("Entre [NOM EMPLOYEUR] et [NOM SALARIÉ].")
    assert hygiene["clean"] is True and hygiene["placeholders"] == 2
    assert m.placeholder_hygiene("Contact: real@example.dz")["clean"] is False


def test_split_is_deterministic_and_write_tasks_filters_splits(tmp_path: Path):
    qa = [
        QALabel(
            id=f"qa_{i:03d}",
            lang="fr",
            question=f"Question {i} ?",
            gold_articles=(GoldArticle(text_key="loi-25-9001", article="5"),),
        )
        for i in range(20)
    ]
    assert split_of("qa_001") == split_of("qa_001")
    dev_path = tmp_path / "tasks_dev.json"
    test_path = tmp_path / "tasks_test.json"
    n_dev = write_tasks_file(dev_path, qa=qa, only_split="dev")
    n_test = write_tasks_file(test_path, qa=qa, only_split="test")
    assert n_dev + n_test == 20 and n_dev > 0 and n_test > 0


def test_legal_judge_caches_verdicts_across_reruns(tmp_path: Path):
    @dataclass
    class FakeCompletion:
        content: str

        @property
        def choices(self):
            return [type("C", (), {"message": type("M", (), {"content": self.content})()})()]

    class FakeClient:
        def __init__(self, reply: str) -> None:
            self.calls = 0
            self.reply = reply
            self.chat = type("Chat", (), {"completions": self})()

        def create(self, **kwargs):
            self.calls += 1
            return FakeCompletion(self.reply)

    cache = tmp_path / "cache.jsonl"
    qa_reply = json.dumps(
        {
            "legal_accuracy": 2,
            "claims": [
                {
                    "claim": "36 mois",
                    "cited_passages": ["p1"],
                    "entailed_by_cited": True,
                    "supporting_passages": ["p1"],
                }
            ],
        }
    )
    client = FakeClient(qa_reply)
    judge = LegalJudge(client, "judge-model", cache_path=cache)
    r1 = judge.judge_qa("36 mois", {"p1": "trente-six (36) mois"}, ["36"])
    # Second instance reads disk cache: 0 API calls
    client2 = FakeClient(qa_reply)
    judge2 = LegalJudge(client2, "judge-model", cache_path=cache)
    r2 = judge2.judge_qa("36 mois", {"p1": "trente-six (36) mois"}, ["36"])

    assert r1 == r2 and r1["citation_f1"] == 1.0 and r1["legal_accuracy"] == 2
    assert client.calls == 1 and client2.calls == 0

    doc_client = FakeClient(
        json.dumps(
            {
                "predicted_count": 2,
                "matched_defect_ids": ["d1"],
                "article_correct_defect_ids": ["d1"],
            }
        )
    )
    doc_res = LegalJudge(doc_client, "m", cache_path=cache).judge_doc_defects(
        "finding",
        [
            DefectLabel(
                defect_id="d1",
                category="contradicted",
                text_key="loi-25-9001",
                article="5",
                description="x",
            )
        ],
    )
    assert doc_res == {
        "precision": 0.5,
        "recall": 1.0,
        "f1": 0.6667,
        "f2": 0.8333,
        "article_accuracy": 1.0,
    }

    draft_client = FakeClient(
        json.dumps(
            {
                "supported_flags": [True] * 10,
                "covered_obligation_ids": ["o1"],
                "internal_contradictions": 0,
            }
        )
    )
    draft_res = LegalJudge(draft_client, "m", cache_path=cache).judge_draft(
        "draft",
        {"p1": "txt"},
        [ObligationLabel(obligation_id="o1", text_key="loi-25-9001", article="5", description="x")],
    )
    assert draft_res["factscore"]["penalized"] == 1.0
    assert draft_res["obligation_coverage"] == 1.0

    # Smoke-check DocLabel & BriefLabel serialization
    assert (
        DocLabel(id="d01", lang="fr", document="files/d01.pdf", instruction="check").to_task()[
            "document"
        ]
        == "files/d01.pdf"
    )
    assert BriefLabel(id="b01", lang="ar", brief="b", instruction="i").to_task()["brief"] == "b"

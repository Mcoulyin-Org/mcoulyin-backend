"""Tests for eval/legal compare, robustness perturbations, diagnostics, and call budget."""

from __future__ import annotations

import json
from pathlib import Path

from eval.legal.compare import compare_runs, render_diff
from eval.legal.perturb import flip_rate, legal_variants
from eval.legal.schemas import GoldArticle, QALabel, split_of
from eval.legal.score import evaluate_answers, render_markdown
from workbench.legal.models import AnswerRecord, Citation
from workbench.llm.client import GenerationResult, GenerationUsage
from workbench.runner import RecordingGateway

FIXTURE_PASSAGES = Path(__file__).resolve().parent / "fixtures" / "legal" / "passages.jsonl"


def test_legal_variants_preserve_split_and_compute_flip_rate():
    fr = QALabel(
        id="qa_fr_01",
        lang="fr",
        question="Quelle est la durée maximale de la période d'essai ?",
        gold_articles=(GoldArticle(text_key="loi-25-9001", article="12 bis"),),
        slices=("numeric",),
    )
    ar = QALabel(
        id="qa_ar_01",
        lang="ar",
        question="ما هي المدة القصوى لفترة التجربة؟",
        gold_articles=(GoldArticle(text_key="loi-25-9001", article="12 bis"),),
    )

    fr_vars = list(legal_variants(fr, seed=0))
    ar_vars = list(legal_variants(ar, seed=0))
    assert len(fr_vars) == 4  # typo, diacritics (strips é), noise, filler
    assert len(ar_vars) == 4  # typo, diacritics (adds harakat), noise, filler
    assert all(v.split == split_of(fr.id) for v in fr_vars)
    assert all("noisy" in v.slices for v in fr_vars)
    # Deterministic across reruns
    assert [v.question for v in legal_variants(ar, seed=0)] == [v.question for v in ar_vars]

    rows = [
        {"id": "qa_fr_01", "refused": False},
        {"id": "qa_fr_01~typo", "refused": True},  # flipped!
        {"id": "qa_ar_01", "refused": False},
        {"id": "qa_ar_01~diacritics", "refused": False},  # stable
    ]
    assert flip_rate(rows) == 0.5


def test_compare_runs_reports_metric_deltas_regressions_and_fixes():
    run_a = {
        "summary": {
            "metrics": {"qa_gold_rate": 0.5, "citation_em_rate": 0.5},
            "qa": [
                {"id": "q1", "passed": True},
                {"id": "q2", "passed": False},
                {"id": "q3", "passed": True},
            ],
        }
    }
    run_b = {
        "summary": {
            "metrics": {"qa_gold_rate": 0.75, "citation_em_rate": 0.5},
            "qa": [
                {"id": "q1", "passed": False},  # regression
                {"id": "q2", "passed": True},  # fix
                {"id": "q3", "passed": True},
            ],
        }
    }
    diff = compare_runs(run_a, run_b)
    assert diff["metrics"]["qa_gold_rate"]["delta"] == 0.25
    assert diff["regressions"] == ["q1"]
    assert diff["fixes"] == ["q2"]
    text = render_diff(diff, "A.json", "B.json")
    assert "regressions (1): q1" in text
    assert "fixes (1): q2" in text


def test_score_emits_cause_ids_slice_lift_watched_and_failure_details(tmp_path: Path):
    labels = [
        QALabel(
            id="qa_fr_01",
            lang="fr",
            question="Période d'essai ?",
            gold_articles=(GoldArticle(text_key="loi-25-9001", article="12 bis"),),
            evidence=("six (6) mois",),
            gold=("6 mois",),
            slices=("numeric",),
        ),
        QALabel(
            id="qa_ar_01",
            lang="ar",
            question="فترة التجربة؟",
            gold_articles=(GoldArticle(text_key="loi-25-9001", article="12 bis"),),
            evidence=("ستة (6) أشهر",),
            gold=("6",),
            slices=("numeric", "cross_lingual"),
        ),
    ]
    records = [
        AnswerRecord(
            id="qa_fr_01",
            answer="La période d'essai est de 6 mois (Loi n° 25-9001, art. 12 bis).",
            refused=False,
            citations=[Citation(text="Loi n° 25-9001", article="12 bis")],
            passages=["f2025090.loi-25-9001.art12bis.0"],
        ),
        AnswerRecord(
            id="qa_ar_01",
            answer="لا توجد مدة محددة (القانون رقم 25-9001، المادة 12 مكرر).",
            refused=False,
            citations=[Citation(text="القانون رقم 25-9001", article="12 bis")],
            passages=["a2025090.loi-25-9001.art12bis.0"],
        ),
    ]
    answers = tmp_path / "answers.json"
    answers.write_text(
        json.dumps([r.model_dump(mode="json") for r in records], ensure_ascii=False),
        encoding="utf-8",
    )

    summary = evaluate_answers(
        answers,
        qa_labels=labels,
        passages_path=FIXTURE_PASSAGES,
        watch_ids=["qa_fr_01", "qa_ar_01"],
    )
    assert summary["metrics"]["evidence_rate"] == 1.0
    assert summary["cause_breakdown"]["wrong_answer"] == {
        "total": 1,
        "fr": 0,
        "ar": 1,
        "ids": ["qa_ar_01"],
    }
    assert summary["by_slice"]["cross_lingual"]["lift"] == 2.0
    assert summary["watched"] == {"qa_fr_01": "pass", "qa_ar_01": "fail (wrong_answer)"}

    md = render_markdown(summary, [], "diag")
    assert "## Watched Cases" in md
    assert "<details><summary>All failed cases</summary>" in md
    assert "qa_ar_01" in md


async def test_recording_gateway_enforces_max_calls_budget(tmp_path: Path):
    class LiveGen:
        async def generate(self, system: str, user: str) -> GenerationResult:
            return GenerationResult("ok", GenerationUsage(1, 5, 5))

    gw = RecordingGateway(LiveGen(), tmp_path / "rec", mode="record", model="m", max_calls=1)
    first = await gw.generate("s", "u1")
    second = await gw.generate("s", "u2")
    assert first.ok and not second.ok and second.error == "eval_budget"

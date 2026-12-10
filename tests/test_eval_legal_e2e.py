"""End-to-end tests for eval/legal: build_tasks -> answers + trace -> score + run_retrieval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from eval.legal.build_tasks import build_split_files
from eval.legal.judge import LegalJudge
from eval.legal.run_retrieval import main as retrieval_main
from eval.legal.schemas import (
    BriefLabel,
    DefectLabel,
    DocLabel,
    GoldArticle,
    ObligationLabel,
    QALabel,
)
from eval.legal.score import evaluate_answers
from eval.legal.score import main as score_main
from workbench.legal.models import AnswerRecord, Citation, Trace

FIXTURE_PASSAGES = Path(__file__).resolve().parent / "fixtures" / "legal" / "passages.jsonl"


def _write_jsonl(path: Path, items: list) -> None:
    path.write_text("\n".join(item.model_dump_json() for item in items) + "\n", encoding="utf-8")


def _sample_labels(labels_dir: Path) -> None:
    labels_dir.mkdir(parents=True, exist_ok=True)
    qa = [
        QALabel(
            id="qa_fr_01",
            lang="fr",
            question="Quelle est la durée maximale de la période d'essai pour les cadres ?",
            expect="answer",
            gold_articles=(GoldArticle(text_key="loi-25-9001", article="12 bis"),),
            gold=("6 mois",),
            slices=("numeric",),
        ),
        QALabel(
            id="qa_fr_02",
            lang="fr",
            question=(
                "Quelle est la durée maximale du contrat à durée déterminée après modification ?"
            ),
            expect="answer",
            gold_articles=(GoldArticle(text_key="dex-25-9002", article="3"),),
            gold=("36 mois",),
            must_not=("24 mois",),
            slices=("amendment",),
        ),
        QALabel(
            id="qa_ar_01",
            lang="ar",
            question="ما هي المدة القصوى لفترة التجربة بالنسبة للإطارات؟",
            expect="answer",
            gold_articles=(GoldArticle(text_key="loi-25-9001", article="12 bis"),),
            gold=("6",),
            slices=("numeric",),
        ),
        QALabel(
            id="qa_ref_01",
            lang="fr",
            question="Quelle est la vitesse de la lumière ?",
            expect="refuse",
            slices=("unanswerable",),
        ),
    ]
    docs = [
        DocLabel(
            id="doc_fr_01",
            lang="fr",
            document="files/d01.pdf",
            instruction="Vérifie ce contrat de travail.",
            defects=(
                DefectLabel(
                    defect_id="d1",
                    category="contradicted",
                    text_key="loi-25-9001",
                    article="12 bis",
                    description="Période d'essai de 12 mois > 6 mois",
                ),
            ),
        )
    ]
    briefs = [
        BriefLabel(
            id="brief_fr_01",
            lang="fr",
            brief="Contrat de travail cadre",
            instruction="Rédige le contrat.",
            expected_obligations=(
                ObligationLabel(
                    obligation_id="ob1",
                    text_key="loi-25-9001",
                    article="12 bis",
                    description="Limiter la période d'essai à 6 mois",
                ),
            ),
            required_sections=("Parties", "Période d'essai"),
        )
    ]
    _write_jsonl(labels_dir / "labels_qa.jsonl", qa)
    _write_jsonl(labels_dir / "labels_docs.jsonl", docs)
    _write_jsonl(labels_dir / "labels_briefs.jsonl", briefs)


def test_build_tasks_and_retrieval_eval_e2e_on_fictional_gazette(tmp_path: Path):
    labels_dir = tmp_path / "labels"
    _sample_labels(labels_dir)
    n_dev, n_test = build_split_files(labels_dir, tmp_path / "tasks")
    assert n_dev + n_test == 6

    out_dir = tmp_path / "results"
    rc = retrieval_main(
        [
            "--label",
            "smoke",
            "--labels",
            str(labels_dir / "labels_qa.jsonl"),
            "--passages",
            str(FIXTURE_PASSAGES),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    json_files = list(out_dir.glob("*-retrieval-smoke.json"))
    md_files = list(out_dir.glob("*-retrieval-smoke.md"))
    assert len(json_files) == 1 and len(md_files) == 1

    data = json.loads(json_files[0].read_text(encoding="utf-8"))
    assert data["overall"]["n"] == 3
    assert data["overall"]["hit@5"] == 1.0
    assert data["overall"]["mrr@10"] >= 0.5
    assert "# Legal Retrieval Eval — smoke" in md_files[0].read_text(encoding="utf-8")


def test_score_e2e_with_traces_attribution_and_cached_judge(tmp_path: Path):
    labels_dir = tmp_path / "labels"
    _sample_labels(labels_dir)

    records = [
        AnswerRecord(
            id="qa_fr_01",
            answer="La période d'essai ne peut excéder 6 mois (Loi n° 25-9001, art. 12 bis).",
            refused=False,
            citations=[Citation(text="Loi n° 25-9001", article="12 bis")],
            passages=["f2025090.loi-25-9001.art12bis.0"],
        ),
        AnswerRecord(
            id="qa_fr_02",
            answer="La durée maximale du CDD est de 36 mois (Décret exécutif n° 25-9002, art. 3).",
            refused=False,
            citations=[Citation(text="Décret exécutif n° 25-9002", article="3")],
            passages=["f2025090.dex-25-9002.art3.0"],
        ),
        AnswerRecord(
            id="qa_ar_01",
            answer="لا تتجاوز فترة التجربة 6 أشهر للإطارات (القانون رقم 25-9001، المادة 12 مكرر).",
            refused=False,
            citations=[Citation(text="القانون رقم 25-9001", article="12 bis")],
            passages=["a2025090.loi-25-9001.art12bis.0"],
        ),
        AnswerRecord.refusal("qa_ref_01", "Cette question ne porte pas sur le droit algérien."),
        AnswerRecord(
            id="doc_fr_01",
            answer="[NON CONFORME] Essai de 12 mois dépasse 6 mois (Loi n° 25-9001, art. 12 bis).",
            refused=False,
            citations=[Citation(text="Loi n° 25-9001", article="12 bis")],
            passages=["f2025090.loi-25-9001.art12bis.0"],
        ),
        AnswerRecord(
            id="brief_fr_01",
            answer=(
                "# Parties\n[NOM EMPLOYEUR]\n# Période d'essai\n"
                "Max 6 mois (Loi n° 25-9001, art. 12 bis)."
            ),
            refused=False,
            citations=[Citation(text="Loi n° 25-9001", article="12 bis")],
            passages=["f2025090.loi-25-9001.art12bis.0"],
        ),
    ]
    answers_path = tmp_path / "answers.json"
    answers_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in records], ensure_ascii=False),
        encoding="utf-8",
    )

    traces = [
        Trace(
            task_id=r.id,
            task_kind="question"
            if r.id.startswith("qa")
            else ("document" if r.id.startswith("doc") else "brief"),
            language="ar" if "_ar_" in r.id else "fr",
            model="ollama/qwen3:8b",
            outcome="refused" if r.refused else "answered",
            llm_calls=2,
            duration_ms=250,
        )
        for r in records
    ]
    for tr, rec in zip(traces, records, strict=True):
        if rec.passages:
            tr.add("search", "Search", passages=list(rec.passages))
    trace_path = tmp_path / "answers.trace.jsonl"
    trace_path.write_text("\n".join(t.model_dump_json() for t in traces) + "\n", encoding="utf-8")

    # 1. CLI run without judge: all PRD thresholds pass -> exit code 0
    out_dir = tmp_path / "results"
    rc = score_main(
        [
            str(answers_path),
            "--labels",
            str(labels_dir),
            "--trace",
            str(trace_path),
            "--passages",
            str(FIXTURE_PASSAGES),
            "--label",
            "e2e",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    md = next(out_dir.glob("*-e2e.md")).read_text(encoding="utf-8")
    assert "## Bilingual Parity (FR vs AR)" in md
    assert "ollama/qwen3:8b" in md

    # 2. Direct call with a fake cached judge covering QA + Doc + Brief
    @dataclass
    class FakeCompletion:
        content: str

        @property
        def choices(self):
            return [type("C", (), {"message": type("M", (), {"content": self.content})()})()]

    class FakeJudgeClient:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": self})()

        def create(self, **kwargs):
            system = kwargs["messages"][0]["content"]
            if "ALCE" in system:
                return FakeCompletion(
                    json.dumps(
                        {
                            "legal_accuracy": 2,
                            "claims": [
                                {
                                    "claim": "6 mois",
                                    "cited_passages": ["f2025090.loi-25-9001.art12bis.0"],
                                    "entailed_by_cited": True,
                                    "supporting_passages": ["f2025090.loi-25-9001.art12bis.0"],
                                }
                            ],
                        }
                    )
                )
            if "ContractNLI" in system:
                return FakeCompletion(
                    json.dumps(
                        {
                            "predicted_count": 1,
                            "matched_defect_ids": ["d1"],
                            "article_correct_defect_ids": ["d1"],
                        }
                    )
                )
            return FakeCompletion(
                json.dumps(
                    {
                        "supported_flags": [True] * 10,
                        "covered_obligation_ids": ["ob1"],
                        "internal_contradictions": 0,
                    }
                )
            )

    from eval.legal.schemas import load_brief_labels, load_doc_labels, load_qa_labels

    judge = LegalJudge(FakeJudgeClient(), "judge-test", cache_path=tmp_path / "judge.jsonl")
    summary = evaluate_answers(
        answers_path,
        qa_labels=load_qa_labels(labels_dir / "labels_qa.jsonl"),
        doc_labels=load_doc_labels(labels_dir / "labels_docs.jsonl"),
        brief_labels=load_brief_labels(labels_dir / "labels_briefs.jsonl"),
        trace_path=trace_path,
        passages_path=FIXTURE_PASSAGES,
        judge=judge,
    )
    assert summary["metrics"]["qa_gold_rate_fr"] == 1.0
    assert summary["metrics"]["qa_gold_rate_ar"] == 1.0
    assert summary["metrics"]["qa_gold_parity_gap"] == 0.0
    assert summary["metrics"]["alce_citation_f1"] == 1.0
    assert summary["metrics"]["doc_defect_f2"] == 1.0
    assert summary["metrics"]["draft_factscore"] == 1.0
    assert summary["causes"] == {}


def test_score_attributes_failure_causes_and_exits_1_on_threshold_breach(tmp_path: Path):
    labels_dir = tmp_path / "labels"
    _sample_labels(labels_dir)

    records = [
        # Retrieval miss: trace searched wrong article and model refused
        AnswerRecord.refusal("qa_fr_01", "Introuvable."),
        # Must-not trap: quotes superseded pre-amendment 24 mois
        AnswerRecord(
            id="qa_fr_02",
            answer="La durée maximale est de 24 mois (Décret exécutif n° 25-9002, art. 3).",
            refused=False,
            citations=[Citation(text="Décret exécutif n° 25-9002", article="3")],
            passages=["f2025090.dex-25-9002.art3.0"],
        ),
        # Wrong citation article (cited art 5 instead of art 12 bis)
        AnswerRecord(
            id="qa_ar_01",
            answer="فترة التجربة هي 6 أشهر (القانون رقم 25-9001، المادة 5).",
            refused=False,
            citations=[Citation(text="القانون رقم 25-9001", article="5")],
            passages=["a2025090.loi-25-9001.art5.0"],
        ),
        # Answered an unanswerable question
        AnswerRecord(
            id="qa_ref_01",
            answer="300 000 km/s (Loi n° 25-9001, art. 1).",
            refused=False,
            citations=[Citation(text="Loi n° 25-9001", article="1")],
            passages=["f2025090.loi-25-9001.art1.0"],
        ),
    ]
    answers_path = tmp_path / "answers.json"
    answers_path.write_text(
        json.dumps([r.model_dump(mode="json") for r in records], ensure_ascii=False),
        encoding="utf-8",
    )

    tr_miss = Trace(
        task_id="qa_fr_01", task_kind="question", language="fr", model="m", outcome="refused"
    )
    tr_miss.add("search", "Wrong passage", passages=["f2025090.loi-25-9001.art1.0"])
    tr_ok = Trace(
        task_id="qa_ar_01", task_kind="question", language="ar", model="m", outcome="answered"
    )
    tr_ok.add("search", "Found right passage", passages=["a2025090.loi-25-9001.art12bis.0"])
    trace_path = tmp_path / "answers.trace.jsonl"
    trace_path.write_text(
        tr_miss.model_dump_json() + "\n" + tr_ok.model_dump_json() + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "results"
    rc = score_main(
        [
            str(answers_path),
            "--labels",
            str(labels_dir),
            "--trace",
            str(trace_path),
            "--passages",
            str(FIXTURE_PASSAGES),
            "--label",
            "failing",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 1
    data = json.loads(next(out_dir.glob("*-failing.json")).read_text(encoding="utf-8"))
    assert data["summary"]["causes"] == {
        "retrieval_miss": 1,
        "must_not_trap": 1,
        "citation_miss": 1,
        "answered_unanswerable": 1,
    }


async def test_full_stack_e2e_gateway_qa_runner_validator_and_eval(tmp_path: Path):
    """End-to-end check wiring PassageRetriever, Gateway, Q&A Agent, Runner, Validator and Eval."""
    from eval.legal.run_retrieval import evaluate_passage_retriever
    from eval.legal.schemas import load_qa_labels
    from scripts.validate_answers import validate_answers_file
    from tests.legal_helpers import make_passage_retriever
    from workbench.agent import AgentDeps, configure, solve
    from workbench.config import Settings
    from workbench.llm.client import GenerationResult, GenerationUsage, Provider
    from workbench.llm.providers import ProviderChain, answer_providers
    from workbench.runner import RunnerSettings, run_file

    labels_dir = tmp_path / "labels"
    _sample_labels(labels_dir)
    qa_labels = load_qa_labels(labels_dir / "labels_qa.jsonl")
    tasks_path = tmp_path / "tasks.json"
    tasks_path.write_text(
        json.dumps([q.to_task() for q in qa_labels], ensure_ascii=False), encoding="utf-8"
    )

    retriever = await make_passage_retriever(tmp_path)
    try:
        # 1. Verify PassageRetriever eval directly (pre- and post-rerank)
        ret_eval = await evaluate_passage_retriever(qa_labels, retriever)
        assert ret_eval["overall"]["n"] == 3
        assert ret_eval["overall"]["hit@5"] >= 0.66

        # 2. Wire LLM_MODEL=ollama/qwen3:8b gateway -> AgentDeps -> runner -> validate -> score
        gw_settings = Settings(data_dir=tmp_path, llm_model="ollama/qwen3:8b")

        class ScriptedOllama:
            def __init__(self, provider: Provider) -> None:
                self.provider = provider

            def generate(self, system: str, user: str) -> GenerationResult:
                if "lumière" in user:
                    return GenerationResult(
                        "NOT_FOUND Cette question est hors du droit algérien.",
                        GenerationUsage(1, 50, 15),
                    )
                if "التجربة" in user:
                    return GenerationResult(
                        "لا تتجاوز فترة التجربة 6 أشهر بالنسبة للإطارات [S1].",
                        GenerationUsage(1, 80, 20),
                    )
                if "modification" in user:
                    return GenerationResult(
                        "Après modification, la durée maximale du CDD est de 36 mois [S1].",
                        GenerationUsage(1, 80, 20),
                    )
                return GenerationResult(
                    "La période d'essai maximale pour les cadres est de 6 mois [S1].",
                    GenerationUsage(1, 80, 20),
                )

        gateway = ProviderChain(
            gw_settings, answer_providers(gw_settings), client_factory=ScriptedOllama
        )
        configure(AgentDeps(retriever=retriever, generator=gateway, model="ollama/qwen3:8b"))
        try:
            answers_path = tmp_path / "answers.json"
            summary = await run_file(
                tasks_path,
                answers_path,
                solver=solve,
                settings=RunnerSettings(workers=2),
            )
            assert summary.total == 4
            assert summary.answered == 3
            assert summary.refused == 1

            # 3. Validate answers.json against tasks + passages
            val = validate_answers_file(
                answers_path, tasks_path=tasks_path, passages_path=FIXTURE_PASSAGES
            )
            assert val.ok, val.errors

            # 4. Score with eval.legal.score using trace + passages
            scored = evaluate_answers(
                answers_path,
                qa_labels=qa_labels,
                trace_path=summary.trace_path,
                passages_path=FIXTURE_PASSAGES,
            )
            assert scored["metrics"]["schema_valid_rate"] == 1.0
            assert scored["metrics"]["passage_integrity_rate"] == 1.0
            assert scored["metrics"]["language_match_rate"] == 1.0
            assert scored["metrics"]["refusal_recall"] == 1.0
            assert scored["metrics"]["false_refusal_rate"] == 0.0
            assert scored["ops"]["models"] == {"ollama/qwen3:8b": 4}
        finally:
            configure(None)
    finally:
        await retriever.client.close()

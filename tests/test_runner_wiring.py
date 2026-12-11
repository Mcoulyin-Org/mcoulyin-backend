"""Tests for runner startup wiring, record/replay quota protection, and 3-workflow E2E."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.validate_answers import validate_answers_file
from tests.legal_helpers import PASSAGES_JSONL, make_passage_retriever
from workbench.agent import solve
from workbench.agent.deps import configured
from workbench.config import Settings
from workbench.llm.client import GenerationResult, GenerationUsage
from workbench.runner import (
    CallTracker,
    MeteredGateway,
    RecordingGateway,
    RunnerSettings,
    configured_agents,
    run_file,
)
from workbench.runner.__main__ import main as cli_main

FIXTURE_DOC = Path(__file__).resolve().parent / "fixtures" / "legal" / "files" / "d01_cdd.txt"


def test_cli_missing_tasks_file_returns_clean_error_code_2(tmp_path: Path, capsys):
    rc = cli_main([str(tmp_path / "missing.json"), str(tmp_path / "answers.json")])
    assert rc == 2
    assert "tasks file not found" in capsys.readouterr().err


async def test_configured_agents_degrades_safely_without_credentials(tmp_path: Path):
    settings = Settings(data_dir=tmp_path, llm_model="")
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"id": "q01", "question": "Durée du CDD ?"}]), encoding="utf-8")
    answers = tmp_path / "answers.json"

    async with configured_agents(app_settings=settings) as ready:
        assert ready is False
        assert configured() is None
        summary = await run_file(tasks, answers, solver=solve)

    assert summary.total == 1 and summary.refused == 1
    assert validate_answers_file(answers, tasks_path=tasks).ok


async def test_runner_qdrant_timeout_reaches_the_retriever(monkeypatch, tmp_path: Path):
    import workbench.runner.bootstrap as bootstrap

    seen: dict[str, float] = {}

    async def fake_build_retriever(**kwargs):
        seen["timeout"] = kwargs["qdrant_timeout_s"]
        return None  # no retriever: the run degrades, which is all this test needs

    monkeypatch.setattr(bootstrap, "_build_retriever", fake_build_retriever)
    monkeypatch.setenv("RUN_QDRANT_TIMEOUT_S", "30")
    settings = Settings(data_dir=tmp_path, llm_model="ollama/qwen3:8b")

    async with configured_agents(app_settings=settings) as ready:
        assert ready is False

    assert seen["timeout"] == 30.0
    assert RunnerSettings.model_fields["qdrant_timeout_s"].default == 20.0


async def test_recording_gateway_records_then_replays_with_zero_live_calls(tmp_path: Path):
    store = tmp_path / "recordings"

    class CountingGen:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, system: str, user: str) -> GenerationResult:
            self.calls += 1
            return GenerationResult(
                f"reply:{user}",
                GenerationUsage(1, 20, 10),
                provider="ollama",
                model="qwen3:8b",
            )

    live = CountingGen()
    rec = RecordingGateway(live, store, mode="record", model="ollama/qwen3:8b")
    r1 = await rec.generate("Today is 2026-12-10. System", "hello")
    assert r1.ok and r1.text == "reply:hello" and live.calls == 1

    # Replay works with inner=None (no API key) and even on a different date line!
    rep = RecordingGateway(None, store, mode="replay", model="ollama/qwen3:8b")
    r2 = await rep.generate("Today is 2026-12-11. System", "hello")
    assert r2.ok and r2.text == "reply:hello" and rep.replay_hits == 1
    assert r2.model_id == "ollama/qwen3:8b"

    miss = await rep.generate("sys", "unseen")
    assert not miss.ok and miss.error == "replay_miss"


async def test_configured_agents_runs_qa_check_and_draft_end_to_end_with_record_and_replay(
    tmp_path: Path,
):
    doc_dir = tmp_path / "files"
    doc_dir.mkdir()
    (doc_dir / "d01_cdd.txt").write_text(FIXTURE_DOC.read_text(encoding="utf-8"), encoding="utf-8")

    tasks_path = tmp_path / "tasks.json"
    tasks_path.write_text(
        json.dumps(
            [
                {"id": "q01", "question": "Quelle est la période d'essai maximale pour un cadre ?"},
                {
                    "id": "d01",
                    "document": "files/d01_cdd.txt",
                    "instruction": "Vérifie ce contrat.",
                },
                {
                    "id": "b01",
                    "brief": "Contrat CDD pour un cadre",
                    "instruction": "Rédige un CDD.",
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    class ScriptedMultiWorkflowGen:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, system: str, user: str) -> GenerationResult:
            self.calls += 1
            low = (system + "\n" + user).lower()
            # 1. Check agent: classify -> plan -> check -> fix
            if "queries" in low and "domain" in low:
                body = json.dumps(
                    {
                        "doc_type": "contrat de travail",
                        "domain": "droit du travail",
                        "queries": ["période d'essai", "durée maximale CDD"],
                    }
                )
            elif "requirements" in low and "source_label" in low:
                body = json.dumps(
                    {
                        "requirements": [
                            {"requirement": "Période d'essai max 6 mois", "source_label": "S1"}
                        ]
                    }
                )
            elif "status" in low and "contradicted" in low:
                body = json.dumps(
                    {
                        "findings": [
                            {
                                "requirement": "Période d'essai max 6 mois",
                                "status": "contradicted",
                                "clause": "C2",
                                "quote": "9 mois",
                                "explanation": "Dépasse 6 mois",
                                "source_label": "S1",
                                "fix": "Limiter à 6 mois.",
                            }
                        ]
                    }
                )
            # 2. Draft agent: extract -> plan -> write
            elif "missing_info" in low or "parameters" in low:
                body = json.dumps(
                    {
                        "doc_type": "CDD",
                        "parties": ["[NOM EMPLOYEUR]", "[NOM SALARIÉ]"],
                        "facts": ["cadre"],
                        "missing_info": ["salaire"],
                        "queries": ["période d'essai cadre"],
                    }
                )
            elif "rédige" in low or "draft" in low:
                body = (
                    "# Contrat de travail CDD\nEntre [NOM EMPLOYEUR] et [NOM SALARIÉ].\n"
                    "La période d'essai ne dépasse pas 6 mois [S1]."
                )
            else:
                body = "La période d'essai maximale pour les cadres est de 6 mois [S1]."
            return GenerationResult(
                body, GenerationUsage(1, 50, 30), provider="ollama", model="qwen3:8b"
            )

    async def read_txt(path: Path) -> list[tuple[int | None, str]]:
        return [(1, path.read_text(encoding="utf-8"))]

    app_cfg = Settings(data_dir=tmp_path, llm_model="ollama/qwen3:8b", rewrite_enabled=False)
    run_cfg = RunnerSettings(workers=1, verify=False)
    rec_dir = tmp_path / "rec"
    live_gen = ScriptedMultiWorkflowGen()

    # Pass 1: record live replies across Q&A + Check + Draft
    answers1 = tmp_path / "answers1.json"
    async with configured_agents(
        app_settings=app_cfg,
        runner_settings=run_cfg,
        record_dir=rec_dir,
        generator=live_gen,
        retriever_factory=lambda: make_passage_retriever(tmp_path / "q1"),
        read_document=read_txt,
    ) as ready:
        assert ready is True
        s1 = await run_file(tasks_path, answers1, solver=solve, settings=run_cfg, resume=False)

    assert configured() is None  # cleaned up on exit
    assert s1.total == 3 and live_gen.calls > 0
    assert validate_answers_file(answers1, tasks_path=tasks_path, passages_path=PASSAGES_JSONL).ok

    # Pass 2: replay with zero live calls and no credentials!
    answers2 = tmp_path / "answers2.json"
    no_key_cfg = Settings(data_dir=tmp_path, llm_model="ollama/qwen3:8b", rewrite_enabled=False)
    async with configured_agents(
        app_settings=no_key_cfg,
        runner_settings=run_cfg,
        replay_dir=rec_dir,
        retriever_factory=lambda: make_passage_retriever(tmp_path / "q2"),
        read_document=read_txt,
    ) as ready:
        assert ready is True
        s2 = await run_file(tasks_path, answers2, solver=solve, settings=run_cfg, resume=False)

    assert s2.total == 3
    assert answers2.read_text(encoding="utf-8") == answers1.read_text(encoding="utf-8")


async def test_live_max_llm_calls_and_per_call_model_reporting(tmp_path: Path):
    """Live runs enforce max_llm_calls across answer+rewrite and report per-call models."""
    responses = [
        GenerationResult(
            "La période d'essai maximale est de 6 mois [S1].",
            GenerationUsage(1, 40, 20),
            provider="gemini",
            model="gemini-3.5-flash-lite",
        ),
        GenerationResult(
            "Fallback answer [S1].",
            GenerationUsage(1, 35, 15),
            provider="groq",
            model="openai/gpt-oss-120b",
        ),
    ]

    class RotatingGen:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, system: str, user: str) -> GenerationResult:
            idx = min(self.calls, len(responses) - 1)
            self.calls += 1
            return responses[idx]

    live = RotatingGen()
    tracker = CallTracker(max_calls=2)
    app_cfg = Settings(data_dir=tmp_path, llm_model="", rewrite_enabled=True)
    run_cfg = RunnerSettings(workers=1, verify=False)

    async with configured_agents(
        app_settings=app_cfg,
        runner_settings=run_cfg,
        max_llm_calls=2,
        tracker=tracker,
        generator=live,
        retriever_factory=lambda: make_passage_retriever(tmp_path / "q_budget"),
    ) as ready:
        assert ready is True
        deps = configured()
        assert deps is not None
        assert isinstance(deps.generator, MeteredGateway)
        assert isinstance(deps.rewrite_generator, MeteredGateway)

        r1 = await deps.rewrite_generator.generate("sys", "u1")
        r2 = await deps.generator.generate("sys", "u2")
        r3 = await deps.generator.generate("sys", "u3")

    assert r1.ok and r2.ok
    assert not r3.ok and r3.error == "eval_budget"
    assert live.calls == 2
    assert tracker.live_calls == 2
    assert dict(tracker.calls_by_model) == {
        "gemini/gemini-3.5-flash-lite": 1,
        "groq/openai/gpt-oss-120b": 1,
    }

    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"id": "q01", "question": "Durée ?"}]), encoding="utf-8")
    answers = tmp_path / "answers.json"
    summary = await run_file(
        tasks,
        answers,
        solver=solve,
        settings=run_cfg,
        resume=False,
        call_counts=tracker.calls_by_model,
    )
    report = summary.report_path.read_text(encoding="utf-8")
    assert "## LLM calls by provider / model" in report
    assert "| `gemini/gemini-3.5-flash-lite` | 1 |" in report
    assert "| `groq/openai/gpt-oss-120b` | 1 |" in report


def test_cli_max_llm_calls_and_env_forwarding(monkeypatch, tmp_path: Path, capsys):
    import workbench.runner.__main__ as run_main
    from workbench.agent.deps import AgentDeps

    tasks = tmp_path / "tasks.json"
    tasks.write_text("[]", encoding="utf-8")
    answers = tmp_path / "answers.json"

    # Negative --max-llm-calls fails cleanly with exit code 2
    assert cli_main([str(tasks), str(answers), "--max-llm-calls", "-1"]) == 2
    assert "--max-llm-calls" in capsys.readouterr().err

    # Standalone --max-llm-calls routes through configured_agents with a CallTracker
    seen_custom: list[dict] = []

    class FakeCtx:
        def __init__(self, **kwargs):
            seen_custom.append(kwargs)

        async def __aenter__(self):
            return True

        async def __aexit__(self, *exc):
            return False

    async def fake_run_file(tasks_p, answers_p, **kwargs):
        seen_custom.append({"call_counts": kwargs.get("call_counts")})
        return type(
            "S",
            (),
            {
                "output_path": answers_p,
                "total": 0,
                "answered": 0,
                "refused": 0,
                "resumed": 0,
                "wall_s": 0.0,
            },
        )()

    monkeypatch.setattr(run_main, "configured_agents", lambda **kw: FakeCtx(**kw))
    monkeypatch.setattr(run_main, "run_file", fake_run_file)
    assert cli_main([str(tasks), str(answers), "--max-llm-calls", "5"]) == 0
    assert seen_custom[0]["max_llm_calls"] == 5
    assert isinstance(seen_custom[0]["tracker"], CallTracker)
    assert seen_custom[0]["tracker"].max_calls == 5

    # RUN_PASSAGES_COLLECTION triggers configured_agents with the env collection
    seen_custom.clear()
    monkeypatch.setenv("RUN_PASSAGES_COLLECTION", "custom_jo")
    assert cli_main([str(tasks), str(answers)]) == 0
    assert seen_custom[0]["collection"] == "custom_jo"
    monkeypatch.delenv("RUN_PASSAGES_COLLECTION")

    # --qdrant-path and RUN_QDRANT_PATH route to configured_agents; conflict with --qdrant-url fails
    assert (
        cli_main(
            [
                str(tasks),
                str(answers),
                "--qdrant-url",
                "http://localhost:6333",
                "--qdrant-path",
                str(tmp_path / "q"),
            ]
        )
        == 2
    )
    seen_custom.clear()
    monkeypatch.setenv("RUN_QDRANT_PATH", str(tmp_path / "local_qdrant"))
    assert cli_main([str(tasks), str(answers)]) == 0
    assert seen_custom[0]["qdrant_path"] == tmp_path / "local_qdrant"
    monkeypatch.delenv("RUN_QDRANT_PATH")

    # Default configure_default() path applies RUN_VERIFY=false and wraps generators
    class DummyClient:
        async def close(self):
            return None

    class DummyRetriever:
        client = DummyClient()

    class DummyGen:
        async def generate(self, system: str, user: str) -> GenerationResult:
            return GenerationResult("ok", GenerationUsage(1), provider="ollama", model="qwen3:8b")

    deps = AgentDeps(
        retriever=DummyRetriever(),  # type: ignore[arg-type]
        generator=DummyGen(),
        rewrite_generator=DummyGen(),
        verify=True,
    )

    async def fake_configure_default():
        return deps

    monkeypatch.setenv("RUN_VERIFY", "false")
    monkeypatch.setattr(run_main, "configure_default", fake_configure_default)
    assert cli_main([str(tasks), str(answers)]) == 0
    assert deps.verify is False
    assert isinstance(deps.generator, MeteredGateway)
    assert isinstance(deps.rewrite_generator, MeteredGateway)

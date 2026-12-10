"""configure_default: the agents' deps from settings, or a clear reason and every task refused."""

from types import SimpleNamespace

import pytest
from qdrant_client import AsyncQdrantClient

from tests.legal_helpers import make_passage_retriever
from tests.test_agent_qa import ScriptedLLM, label_of
from tests.test_agent_verify import verdict
from workbench.agent import configure, solve, wiring
from workbench.agent.deps import configured
from workbench.config import get_settings
from workbench.legal.models import Task

ART5_TEXT = "Le contrat de travail à durée déterminée ne peut excéder"


class FakeGateway(ScriptedLLM):
    def for_rewrite(self):
        return self


@pytest.fixture
async def index(tmp_path):
    """The fixture gazette in an in-memory Qdrant, under the default collection name."""
    retriever = await make_passage_retriever(tmp_path, "jo_passages")
    yield retriever
    await retriever.client.close()
    configure(None)


@pytest.fixture
def settings():
    return get_settings().model_copy(update={"llm_model": "fake/model", "rewrite_enabled": False})


def patch_models(monkeypatch, index, gateway):
    monkeypatch.setattr(wiring, "build_gateway", lambda cfg: gateway)
    monkeypatch.setattr(wiring, "get_dense_encoder", lambda s: index.dense)
    monkeypatch.setattr(wiring, "get_sparse_encoder", lambda s: index.sparse)
    monkeypatch.setattr(wiring, "get_reranker", lambda s: index.reranker)
    monkeypatch.setattr(
        wiring, "answer_providers", lambda cfg: [SimpleNamespace(name="groq", model="gpt-x")]
    )


async def test_ready_deps_search_the_passage_collection_with_the_gateway(
    monkeypatch, index, settings
):
    gateway = FakeGateway()
    patch_models(monkeypatch, index, gateway)
    deps, reason = await wiring.build_default_deps(settings, client=index.client)
    assert deps is not None and reason == "ready: fake/model, collection 'jo_passages'"
    assert deps.retriever.collection == "jo_passages"
    assert deps.generator is gateway and deps.rewrite_generator is gateway
    assert deps.model == "fake/model" and deps.rewriter is None


async def test_solve_answers_once_configured(monkeypatch, index, settings):
    answer = "24 mois {}."  # then the verifier (on by default) confirms the claim
    gateway = FakeGateway(lambda system: answer.format(label_of(system, ART5_TEXT)), verdict(True))
    patch_models(monkeypatch, index, gateway)
    monkeypatch.setattr(wiring, "AsyncQdrantClient", lambda **kwargs: index.client)
    assert await wiring.configure_default(settings) is configured()
    record, trace = await solve(
        Task(id="q01", question="durée maximale du contrat à durée déterminée")
    )
    assert not record.refused and trace.model == "fake/model"


async def test_the_model_name_falls_back_to_the_first_provider(monkeypatch, index, settings):
    patch_models(monkeypatch, index, FakeGateway())
    deps, _ = await wiring.build_default_deps(
        settings.model_copy(update={"llm_model": "", "rewrite_enabled": True}), client=index.client
    )
    assert deps.model == "groq/gpt-x" and deps.rewriter is not None


async def test_no_llm_means_no_deps(monkeypatch, index, settings):
    patch_models(monkeypatch, index, None)
    deps, reason = await wiring.build_default_deps(settings, client=index.client)
    assert deps is None and reason.startswith("no LLM configured")


async def test_a_missing_collection_means_no_deps(monkeypatch, index, settings):
    patch_models(monkeypatch, index, FakeGateway())
    empty = AsyncQdrantClient(location=":memory:")
    deps, reason = await wiring.build_default_deps(settings, client=empty)
    assert deps is None and "'jo_passages' not found" in reason


async def test_an_unreachable_qdrant_means_no_deps(monkeypatch, index, settings):
    patch_models(monkeypatch, index, FakeGateway())

    class Down:
        async def collection_exists(self, name):
            raise ConnectionError("refused")

    deps, reason = await wiring.build_default_deps(settings, client=Down())
    assert deps is None and reason.startswith("Qdrant unreachable") and "ConnectionError" in reason


async def test_missing_model_files_mean_no_deps(monkeypatch, index, settings):
    patch_models(monkeypatch, index, FakeGateway())

    def missing(_settings):
        raise FileNotFoundError("embedder")

    monkeypatch.setattr(wiring, "get_dense_encoder", missing)
    deps, reason = await wiring.build_default_deps(settings, client=index.client)
    assert deps is None and "FileNotFoundError" in reason


async def test_configure_default_clears_stale_deps_when_nothing_is_ready(monkeypatch, index):
    configure(SimpleNamespace())  # whatever was there before

    async def nothing(settings=None):
        return None, "no LLM configured"

    monkeypatch.setattr(wiring, "build_default_deps", nothing)
    assert await wiring.configure_default() is None and configured() is None


def test_the_run_command_configures_the_agents_before_running(monkeypatch, tmp_path):
    import workbench.runner.__main__ as run_main

    calls = []

    async def fake_configure():
        calls.append("configure")

    async def fake_run_file(tasks, answers, **kwargs):
        calls.append("run")
        return SimpleNamespace(
            output_path=answers, total=0, answered=0, refused=0, resumed=0, wall_s=0.0
        )

    monkeypatch.setattr(run_main, "configure_default", fake_configure)
    monkeypatch.setattr(run_main, "run_file", fake_run_file)
    assert run_main.main([str(tmp_path / "tasks.json"), str(tmp_path / "answers.json")]) == 0
    assert calls == ["configure", "run"]

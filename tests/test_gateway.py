"""AI gateway tests (PRD FR-10): LLM_MODEL=<provider>/<model> override and Ollama provider."""

from __future__ import annotations

from pathlib import Path

import pytest

from workbench.config import Settings
from workbench.llm.client import GenerationResult, GenerationUsage, OpenRouterClient, Provider
from workbench.llm.providers import (
    GEMINI_BASE_URL,
    GROQ_BASE_URL,
    OLLAMA_BASE_URL,
    ProviderChain,
    answer_providers,
    build_gateway,
    daily_calls,
    parse_llm_model,
    rewrite_providers,
)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("gemini/gemini-3.5-flash-lite", ("gemini", "gemini-3.5-flash-lite")),
        ("groq/openai/gpt-oss-120b", ("groq", "openai/gpt-oss-120b")),
        (
            "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
            ("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free"),
        ),
        ("cloudflare/@cf/zai-org/glm-4.7-flash", ("cloudflare", "@cf/zai-org/glm-4.7-flash")),
        ("ollama/qwen3:8b", ("ollama", "qwen3:8b")),
        ("OPENAI/gpt-4o-mini", ("openai", "gpt-4o-mini")),
    ],
)
def test_parse_llm_model_handles_nested_slashes_and_case(spec: str, expected: tuple[str, str]):
    assert parse_llm_model(spec) == expected


@pytest.mark.parametrize("bad", ["gemini", "/model", "ollama/", "unknown/foo", ""])
def test_parse_llm_model_rejects_invalid_specs(bad: str):
    with pytest.raises(ValueError):
        parse_llm_model(bad)


def test_llm_model_overrides_both_answer_and_rewrite_chains(tmp_path: Path):
    s = Settings(
        data_dir=tmp_path,
        gemini_api_key="g-key",
        groq_api_key="q-key",
        openrouter_api_key="or-key",
        llm_model="groq/openai/gpt-oss-120b",
    )

    ans = answer_providers(s)
    rew = rewrite_providers(s)

    assert len(ans) == 1 and len(rew) == 1
    assert ans[0].name == "groq"
    assert ans[0].base_url == GROQ_BASE_URL
    assert ans[0].model == "openai/gpt-oss-120b"
    assert ans[0].extra == {"reasoning_effort": "low"}
    assert rew == ans


def test_llm_model_with_gemini_keeps_all_configured_keys_for_that_model(tmp_path: Path):
    s = Settings(
        data_dir=tmp_path,
        gemini_api_keys="k1,k2",
        llm_model="gemini/gemini-3.8-flash",
    )

    providers = answer_providers(s)

    assert len(providers) == 2
    assert all(p.name == "gemini" and p.base_url == GEMINI_BASE_URL for p in providers)
    assert all(p.model == "gemini-3.8-flash" for p in providers)
    assert all(p.extra == {"reasoning_effort": "none"} for p in providers)


def test_ollama_gateway_needs_no_key_and_writes_no_quota_file(tmp_path: Path):
    s = Settings(
        data_dir=tmp_path,
        llm_model="ollama/qwen3:8b",
        ollama_base_url="http://127.0.0.1:11434/v1",
        ollama_timeout_s=95,
    )

    providers = answer_providers(s)
    assert len(providers) == 1
    p = providers[0]
    assert p.name == "ollama"
    assert p.base_url == "http://127.0.0.1:11434/v1"
    assert p.model == "qwen3:8b"
    assert p.unlimited is True
    assert p.timeout_s == 95
    assert p.extra == {"seed": 0}
    assert daily_calls(s) == 0


def test_ollama_reasoning_effort_is_sent_only_when_set(tmp_path: Path):
    base = {"data_dir": tmp_path, "llm_model": "ollama/gemma4:e4b"}

    off = answer_providers(Settings(**base, ollama_reasoning_effort="none"))
    assert off[0].extra == {"seed": 0, "reasoning_effort": "none"}

    # Reasoning allowed: the field stays out, as with no setting at all
    kept = Settings(**base, ollama_reasoning_effort="none", llm_disable_reasoning=False)
    assert answer_providers(kept)[0].extra == {"seed": 0}


async def test_ollama_provider_chain_serves_calls_without_creating_quota_files(tmp_path: Path):
    s = Settings(data_dir=tmp_path, llm_model="ollama/qwen3:8b")

    class FakeOllama:
        def __init__(self, provider: Provider) -> None:
            self.provider = provider
            self.calls = 0

        def generate(self, system: str, user: str) -> GenerationResult:
            self.calls += 1
            return GenerationResult(f"ok:{self.provider.model}", GenerationUsage(1, 10, 5))

    chain = ProviderChain(s, answer_providers(s), client_factory=FakeOllama)
    res1 = await chain.generate("sys", "q1")
    res2 = await chain.for_rewrite().generate("sys", "q2")

    assert res1.ok and res1.provider == "ollama" and res1.model == "qwen3:8b"
    assert res1.model_id == "ollama/qwen3:8b"
    assert res2.ok and res2.model_id == "ollama/qwen3:8b"
    assert not (tmp_path / "llm_providers").exists()


def test_openai_compatible_gateway_supports_custom_base_url(tmp_path: Path):
    s = Settings(
        data_dir=tmp_path,
        openai_api_key="sk-test",
        openai_base_url="https://api.example.test/v1",
        llm_model="openai/custom-model-v1",
    )

    providers = answer_providers(s)
    assert len(providers) == 1
    assert providers[0].name == "openai"
    assert providers[0].base_url == "https://api.example.test/v1"
    assert providers[0].model == "custom-model-v1"
    assert providers[0].unlimited is True


def test_missing_credentials_for_override_returns_none_gateway(tmp_path: Path):
    s = Settings(data_dir=tmp_path, llm_model="gemini/gemini-3.5-flash-lite")

    assert answer_providers(s) == []
    assert build_gateway(s) is None


def test_build_gateway_returns_chain_for_ollama_and_sends_temperature_zero(tmp_path: Path):
    s = Settings(data_dir=tmp_path, llm_model="ollama/qwen3:8b")
    gw = build_gateway(s)
    assert gw is not None
    assert gw.names == ["ollama"]

    provider = answer_providers(s)[0]
    assert provider.base_url == OLLAMA_BASE_URL
    client = OpenRouterClient(s, provider=provider)
    req = client._request("sys", "usr")
    assert req["model"] == "qwen3:8b"
    assert req["temperature"] == 0.0
    assert req["seed"] == 0
    assert req["timeout"] == s.ollama_timeout_s

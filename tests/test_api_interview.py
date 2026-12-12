"""``POST /api/v1/interview/next``: auth, validation, and a step with the agent stubbed."""

import json
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.test_api_tasks_passages import AUTH, SPLIT, FixtureRetriever, build
from workbench.agent.deps import AgentDeps, configure
from workbench.agent.interview import Choice, Fact, InterviewQuestion, InterviewStep
from workbench.api import interview as interview_api
from workbench.interview_cache import InterviewCache, interview_key
from workbench.legal.models import Citation
from workbench.llm.client import GenerationResult, GenerationUsage

URL = "/api/v1/interview/next"
ROOT = {"kind": "question", "text": "Combien de temps dure ma période d'essai ?"}
STEP = {"question_id": "q1", "question": "Êtes-vous cadre ?", "answer": "Oui", "choice_id": "c1"}
FINDING = {
    "requirement": 2,
    "status": "contradicted",
    "rule": "La période d'essai ne peut excéder six mois pour les cadres.",
    "issue": "La clause prévoit huit mois.",
    "fix": "Six mois au plus.",
    "clause": {"id": "C4", "title": "Essai", "page": 1},
    "quote": "huit (8) mois",
    "citations": [{"text": "Loi n° 25-9001", "article": "12 bis"}],
    "passages": [SPLIT],
}


@pytest.fixture
def client(tmp_path: Path) -> Generator[TestClient]:
    with build(tmp_path) as test_client:
        yield test_client


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace the agent: a question at the root, ``ready`` below it; records each call."""
    calls = []

    async def fake_next_question(root, path, passages, deps=None):
        calls.append({"root": root, "path": path, "passages": passages})
        if path:
            return InterviewStep(
                type="ready",
                facts=[Fact(question=s.question, answer=s.answer) for s in path],
                passages=passages,
                reason="settled",
            )
        question = InterviewQuestion(
            id="q1",
            text="Êtes-vous cadre ?",
            choices=[Choice(id="c1", label="Oui"), Choice(id="c2", label="Non")],
            free_text=False,
            why="La durée dépend de la catégorie (Loi n° 25-9001, art. 20).",
            citations=[Citation(text="Loi n° 25-9001", article="20")],
            passages=[SPLIT],
        )
        return InterviewStep(type="question", question=question, passages=[SPLIT])

    monkeypatch.setattr(interview_api, "next_question", fake_next_question)
    return calls


def test_the_root_gets_a_grounded_question(client, asked) -> None:
    response = client.post(URL, json={"root": ROOT}, headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "question" and body["passages"] == [SPLIT]
    assert body["question"]["choices"] == [
        {"id": "c1", "label": "Oui"},
        {"id": "c2", "label": "Non"},
    ]
    assert body["question"]["citations"] == [{"text": "Loi n° 25-9001", "article": "20"}]
    assert "facts" not in body and "reason" not in body
    assert asked[0]["path"] == [] and asked[0]["passages"] == []


def test_a_path_is_forwarded_and_ends_ready(client, asked) -> None:
    response = client.post(
        URL, json={"root": ROOT, "path": [STEP], "passages": [SPLIT]}, headers=AUTH
    )
    assert response.status_code == 200
    assert response.json() == {
        "type": "ready",
        "facts": [{"question": "Êtes-vous cadre ?", "answer": "Oui"}],
        "passages": [SPLIT],
        "reason": "settled",
    }
    assert asked[0]["path"][0].choice_id == "c1" and asked[0]["passages"] == [SPLIT]


def test_a_path_step_may_carry_the_choices_it_offered(client, asked) -> None:
    step = {**STEP, "choices": ["Oui", "Non"]}
    response = client.post(URL, json={"root": ROOT, "path": [step]}, headers=AUTH)
    assert response.status_code == 200
    assert asked[0]["path"][0].choices == ["Oui", "Non"]


def test_a_finding_root_carries_its_finding(client, asked) -> None:
    root = {"kind": "finding", "text": "Contrat fictif", "finding": FINDING}
    assert client.post(URL, json={"root": root}, headers=AUTH).status_code == 200
    assert asked[0]["root"].finding["passages"] == [SPLIT]
    assert asked[0]["root"].finding["issue"] == "La clause prévoit huit mois."


def test_the_interview_needs_the_api_key(client, asked) -> None:
    assert client.post(URL, json={"root": ROOT}).status_code == 401
    wrong = {"Authorization": "Bearer wrong"}
    assert client.post(URL, json={"root": ROOT}, headers=wrong).status_code == 401
    assert not asked


@pytest.mark.parametrize(
    "body",
    [
        {},  # no root
        {"root": {"kind": "chat", "text": "x"}},  # unknown kind
        {"root": {"kind": "question", "text": "   "}},  # empty text
        {"root": {"kind": "question", "text": "x" * 4_001}},  # text too long
        {"root": {"kind": "finding", "text": "x"}},  # a finding root without its finding
        {"root": {**ROOT, "finding": FINDING}},  # a finding on another root
        {"root": {"kind": "finding", "text": "x", "finding": {**FINDING, "x": 1}}},  # unknown key
        {"root": ROOT, "path": [STEP] * 7},  # deeper than 6
        {"root": ROOT, "path": [{**STEP, "answer": "x" * 501}]},  # answer too long
        {"root": ROOT, "path": [{**STEP, "answer": " "}]},  # blank answer
        {"root": ROOT, "passages": ["not-an-id"]},  # bad passage ID
        {"root": ROOT, "passages": [SPLIT] * 41},  # too many passages
        {"root": ROOT, "extra": True},  # unknown key
    ],
)
def test_invalid_requests_are_422_without_a_call(client, asked, body) -> None:
    response = client.post(URL, json=body, headers=AUTH)
    assert response.status_code == 422
    assert "error" in response.json()
    assert not asked


def test_the_interview_is_rate_limited(tmp_path, asked) -> None:
    with build(tmp_path, chat_rate_limit_requests=1) as limited:
        assert limited.post(URL, json={"root": ROOT}, headers=AUTH).status_code == 200
        assert limited.post(URL, json={"root": ROOT}, headers=AUTH).status_code == 429


def test_the_real_agent_is_ready_when_nothing_is_configured(client) -> None:
    response = client.post(URL, json={"root": ROOT}, headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {
        "type": "ready",
        "facts": [],
        "passages": [],
        "reason": "unavailable",
    }


def ask(system):
    return json.dumps(
        {
            "type": "question",
            "text": "La convocation fictive a-t-elle été écrite ?",
            "choices": ["Oui", "Non"],
            "why": "Un délai minimum sépare la convocation de l'entretien [S1].",
        }
    )


@pytest.fixture
def scripted() -> Generator[list]:
    """The real agent on the fixture gazette (lookups only), with a scripted LLM."""
    from tests.test_agent_qa import ScriptedLLM

    llm = ScriptedLLM()
    configure(AgentDeps(retriever=FixtureRetriever(), generator=llm, model="fake/model"))
    yield llm
    configure(None)


def test_a_grounded_step_is_served_from_the_cache_the_second_time(client, scripted) -> None:
    scripted.replies += [ask]
    body = {"root": ROOT, "path": [STEP], "passages": [SPLIT]}
    first = client.post(URL, json=body, headers=AUTH)
    assert first.status_code == 200 and first.json()["type"] == "question"
    assert len(scripted.prompts) == 1

    again = client.post(URL, json=body, headers=AUTH)
    assert again.json() == first.json()
    assert len(scripted.prompts) == 1  # 0 generator calls on the second request

    other = {**body, "path": [{**STEP, "answer": "Non"}]}  # another answer: another node
    scripted.replies += [ask]
    assert client.post(URL, json=other, headers=AUTH).status_code == 200
    assert len(scripted.prompts) == 2


def test_a_failed_step_is_not_cached(client, scripted) -> None:
    failed = GenerationResult(None, GenerationUsage(llm_calls=1), error="providers_exhausted")
    scripted.replies += [failed, ask]
    body = {"root": ROOT, "path": [STEP], "passages": [SPLIT]}
    first = client.post(URL, json=body, headers=AUTH).json()
    assert first["type"] == "ready" and first["reason"] == "unavailable"

    second = client.post(URL, json=body, headers=AUTH).json()
    assert second["type"] == "question" and len(scripted.prompts) == 2


def test_cache_entries_expire_and_the_oldest_goes_first() -> None:
    now = [0.0]
    cache = InterviewCache(size=2, ttl_s=10, clock=lambda: now[0])
    keys = [interview_key("question", f"Q {i}", [("q1", "Oui")], "fr", "v1") for i in range(3)]
    for key in keys:
        cache.put(key, {"type": "ready"})
    assert cache.get(keys[0]) is None and cache.get(keys[2]) == {"type": "ready"}
    now[0] = 11
    assert cache.get(keys[2]) is None
    assert interview_key("question", " q  0 ", [("q1", " OUI")], "fr", "v1") == keys[0]

"""``POST /api/v1/interview/next``: auth, validation, and a step with the agent stubbed."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.test_api_tasks_passages import AUTH, SPLIT, build
from workbench.agent.interview import Choice, Fact, InterviewQuestion, InterviewStep
from workbench.api import interview as interview_api
from workbench.legal.models import Citation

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

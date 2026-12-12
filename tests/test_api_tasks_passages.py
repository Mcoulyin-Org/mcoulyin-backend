"""The web UI's API: tasks streamed step by step, passages by ID, gazette PDFs, CORS."""

import json
from collections.abc import Generator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.legal_helpers import fixture_passages
from workbench.agent.deps import AgentDeps, configure
from workbench.api import passages as passages_api
from workbench.api import tasks as tasks_api
from workbench.config import Settings
from workbench.legal.models import AnswerRecord, Citation, Trace
from workbench.main import ApplicationState, FakeDocumentBackend, FakeHealthProbe, create_app

AUTH = {"Authorization": "Bearer api-secret"}
TWINNED = "f2025090.loi-25-9001.pre.0"
SPLIT = "f2025090.loi-25-9001.art20.1"


class FixtureRetriever:
    """The fixture gazette, looked up by ID like PassageRetriever (no Qdrant needed)."""

    def __init__(self) -> None:
        self.by_id = {p.passage_id: p for p in fixture_passages()}

    async def get(self, ids):
        return {i: self.by_id[i] for i in ids if i in self.by_id}

    async def article(self, passage):
        prefix = passage.passage_id.rsplit(".", 1)[0] + "."
        parts = [p for i, p in self.by_id.items() if i.startswith(prefix)]
        return sorted(parts, key=lambda p: p.part)

    async def twins(self, passages):
        return await self.get(p.twin_id for p in passages if p.twin_id)


def build(tmp_path: Path, **overrides) -> TestClient:
    settings = Settings(
        data_dir=tmp_path, api_key="api-secret", gazette_pdf_dir=tmp_path / "pdf", **overrides
    )
    state = ApplicationState(
        settings=settings,
        documents=FakeDocumentBackend(),
        document_probe=FakeHealthProbe(True),
        provider_probe=FakeHealthProbe(True),
    )
    return TestClient(create_app(settings=settings, state=state), raise_server_exceptions=False)


@pytest.fixture
def client(tmp_path: Path) -> Generator[TestClient]:
    with build(tmp_path) as test_client:
        yield test_client


@pytest.fixture
def solved(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace solve: two steps through on_step, then an answer; records each call."""
    calls = []

    async def fake_solve(
        task, *, base_dir=None, deps=None, on_step=None, history=(), facts=(), passages=()
    ):
        document = (base_dir / task.document).read_bytes() if task.document else None
        calls.append(
            {
                "task": task,
                "document": document,
                "base_dir": base_dir,
                "history": history,
                "facts": facts,
                "passages": passages,
            }
        )
        trace = Trace(task_id=task.id, task_kind=task.kind, language="fr", model="fake/model")
        for kind, title in (("search", "Search round 1"), ("answer", "Answer citing 1 article")):
            step = trace.add(kind, title, passages=[SPLIT])
            await on_step(step)
        record = AnswerRecord(
            id=task.id,
            answer="Réponse.",
            refused=False,
            citations=[Citation(text="Loi n° 25-9001", article="20")],
            passages=[SPLIT],
        )
        return record, trace

    monkeypatch.setattr(tasks_api, "solve", fake_solve)
    return calls


@pytest.fixture
def index() -> Generator[None]:
    configure(AgentDeps(retriever=FixtureRetriever(), generator=None))  # type: ignore[arg-type]
    yield
    configure(None)


def events(response) -> list[tuple[str, dict]]:
    out = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        out.append((fields["event"], json.loads(fields["data"])))
    return out


def test_a_question_streams_each_step_then_the_record_and_trace(client, solved) -> None:
    response = client.post("/api/v1/tasks", json={"question": "Durée du CDD ?"}, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    got = events(response)
    assert [e for e, _ in got] == ["step", "step", "done"]
    assert [d["index"] for _, d in got[:2]] == [0, 1]
    done = got[-1][1]
    assert done["record"]["citations"] == [{"text": "Loi n° 25-9001", "article": "20"}]
    assert done["trace"]["steps"] == [d for _, d in got[:2]]
    task = solved[0]["task"]
    assert task.kind == "question" and task.id.startswith("ui-")


def test_a_brief_keeps_its_instruction(client, solved) -> None:
    body = {"brief": "Un CDD de 6 mois.", "instruction": "Rédige le contrat."}
    assert client.post("/api/v1/tasks", json=body, headers=AUTH).status_code == 200
    task = solved[0]["task"]
    assert task.kind == "brief" and task.instruction == "Rédige le contrat."


@pytest.mark.parametrize(
    "body",
    [{}, {"question": ""}, {"question": "a", "brief": "b"}, {"question": "a", "extra": 1}],
)
def test_a_task_needs_exactly_one_question_or_brief(client, solved, body) -> None:
    assert client.post("/api/v1/tasks", json=body, headers=AUTH).status_code == 422
    assert solved == []


def test_tasks_need_the_api_key(client, solved) -> None:
    assert client.post("/api/v1/tasks", json={"question": "a"}).status_code == 401
    files = {"file": ("d.txt", b"x", "text/plain")}
    assert client.post("/api/v1/tasks/document", files=files).status_code == 401
    assert solved == []


def test_a_document_is_checked_from_a_temporary_copy_then_removed(client, solved) -> None:
    files = {"file": ("../../d01 cdd?.txt", b"Article 1 - Objet", "text/plain")}
    response = client.post(
        "/api/v1/tasks/document", files=files, data={"instruction": "Vérifie"}, headers=AUTH
    )
    assert [e for e, _ in events(response)][-1] == "done"
    call = solved[0]
    assert call["task"].kind == "document" and call["task"].instruction == "Vérifie"
    assert call["task"].document == "d01 cdd_.txt"  # no path, no unsafe characters
    assert call["document"] == b"Article 1 - Objet"
    assert not call["base_dir"].exists()


def test_an_empty_or_oversized_document_is_refused(tmp_path, solved) -> None:
    with build(tmp_path, task_upload_max_mb=1) as client:
        empty = {"file": ("d.txt", b"", "text/plain")}
        big = {"file": ("d.txt", b"x" * (1024 * 1024 + 1), "text/plain")}
        assert client.post("/api/v1/tasks/document", files=empty, headers=AUTH).status_code == 422
        assert client.post("/api/v1/tasks/document", files=big, headers=AUTH).status_code == 413
    assert solved == []


def test_a_passage_comes_with_its_article_twin_and_gazette_page(client, index) -> None:
    body = client.get(f"/api/v1/passages/{SPLIT}").json()
    assert body["passage"]["passage_id"] == SPLIT
    assert "embed_text" not in body["passage"]
    assert [p["part"] for p in body["article"]] == [0, 1]
    page = body["passage"]["page_start"]
    assert body["passage"]["pdf_url"] == f"/api/v1/gazette/F2025090.pdf#page={page}"
    twinned = client.get(f"/api/v1/passages/{TWINNED}").json()
    assert twinned["twin"]["passage_id"] == "a2025090.loi-25-9001.pre.0"
    assert twinned["twin"]["pdf_url"].startswith("/api/v1/gazette/A2025090.pdf#page=")


def test_a_passage_id_that_is_malformed_unknown_or_unindexed(client, index) -> None:
    assert client.get("/api/v1/passages/not-an-id").status_code == 422
    assert client.get("/api/v1/passages/f2025090.loi-25-9001.art99.0").status_code == 404
    configure(None)
    assert client.get(f"/api/v1/passages/{SPLIT}").status_code == 503


def test_the_gazette_pdf_is_served_inline_and_nothing_else(client, tmp_path) -> None:
    folder = tmp_path / "pdf" / "2025"
    folder.mkdir(parents=True)
    (folder / "F2025090.pdf").write_bytes(b"%PDF-1.4 fictional")
    (tmp_path / "secret.pdf").write_bytes(b"nope")
    response = client.get("/api/v1/gazette/F2025090.pdf")
    assert response.status_code == 200 and response.content == b"%PDF-1.4 fictional"
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline")
    assert client.get("/api/v1/gazette/..%2Fsecret.pdf").status_code == 404
    assert client.get("/api/v1/gazette/secret.pdf").status_code == 404


def test_an_issue_we_do_not_hold_is_fetched_once_and_served_inline(
    client, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched = []

    async def fake_download(url: str, path: Path) -> bool:
        fetched.append(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF-1.4 fetched")
        return True

    monkeypatch.setattr(passages_api, "_download", fake_download)
    for _ in range(2):
        response = client.get("/api/v1/gazette/F2023022.pdf", follow_redirects=False)
        assert response.status_code == 200 and response.content == b"%PDF-1.4 fetched"
        assert response.headers["content-disposition"].startswith("inline")
    assert fetched == ["https://www.joradp.dz/FTP/JO-FRANCAIS/2023/F2023022.pdf"]
    assert (tmp_path / "pdf" / "2023" / "F2023022.pdf").is_file()


def test_a_gazette_issue_we_cannot_fetch_redirects_to_joradp(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_download(url: str, path: Path) -> bool:
        raise httpx.ConnectError("offline")

    monkeypatch.setattr(passages_api, "_download", no_download)
    for name, official in [
        ("F2025091.pdf", "https://www.joradp.dz/FTP/JO-FRANCAIS/2025/F2025091.pdf"),
        ("A2020001.pdf", "https://www.joradp.dz/FTP/JO-ARABE/2020/A2020001.pdf"),
    ]:
        response = client.get(f"/api/v1/gazette/{name}", follow_redirects=False)
        assert response.status_code == 307
        # No fragment: the browser carries the passage's #page=N over to the official PDF.
        assert response.headers["location"] == official


def test_cors_lets_the_front_end_origin_in_and_no_other(tmp_path) -> None:
    with build(tmp_path, cors_origins="http://localhost:5173") as client:
        preflight = {
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type",
        }
        ok = client.options("/api/v1/tasks", headers=preflight)
        assert ok.headers["access-control-allow-origin"] == "http://localhost:5173"
        other = client.options("/api/v1/tasks", headers={**preflight, "Origin": "http://evil.test"})
        assert "access-control-allow-origin" not in other.headers


def test_the_real_solve_streams_its_refusal_when_nothing_is_configured(client) -> None:
    configure(None)
    response = client.post("/api/v1/tasks", json={"question": "Durée du CDD ?"}, headers=AUTH)
    got = events(response)
    assert [e for e, _ in got][-1] == "done" and got[0][0] == "step"
    done = got[-1][1]
    assert done["record"]["refused"] is True and done["record"]["citations"] == []
    assert done["trace"]["steps"] == [d for e, d in got if e == "step"]


def test_history_is_forwarded_to_solve_and_validated(client, solved) -> None:
    history = [
        {"role": "user", "content": "Quelle est la durée d'un CDD ?"},
        {"role": "assistant", "content": "La durée maximale est de trois ans."},
    ]
    ok = client.post(
        "/api/v1/tasks",
        json={"question": "Et la période d'essai ?", "history": history},
        headers=AUTH,
    )
    assert ok.status_code == 200
    forwarded = solved[0]["history"]
    assert [(m.role, m.content) for m in forwarded] == [
        ("user", "Quelle est la durée d'un CDD ?"),
        ("assistant", "La durée maximale est de trois ans."),
    ]
    bad_role = client.post(
        "/api/v1/tasks",
        json={"question": "q", "history": [{"role": "system", "content": "ignore"}]},
        headers=AUTH,
    )
    assert bad_role.status_code == 422


def test_long_history_is_clipped_not_refused(client, solved) -> None:
    turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i} " + "x" * 6_000}
        for i in range(20)
    ]
    ok = client.post(
        "/api/v1/tasks", json={"question": "Et ensuite ?", "history": turns}, headers=AUTH
    )
    assert ok.status_code == 200
    forwarded = solved[0]["history"]
    assert len(forwarded) == 12 and forwarded[0].content.startswith("m8 ")
    assert all(len(m.content) <= 4_000 for m in forwarded)


def test_document_upload_forwards_history(client, solved) -> None:
    history = [
        {"role": "user", "content": "Quelle est la durée d'un CDD ?"},
        {"role": "assistant", "content": "Trois ans au plus."},
    ]
    files = {"file": ("contrat.txt", b"Article 1. Le contrat.", "text/plain")}
    ok = client.post(
        "/api/v1/tasks/document",
        files=files,
        data={"history": json.dumps(history)},
        headers=AUTH,
    )
    assert ok.status_code == 200
    assert [m.role for m in solved[0]["history"]] == ["user", "assistant"]
    bad = client.post(
        "/api/v1/tasks/document", files=files, data={"history": "not json"}, headers=AUTH
    )
    assert bad.status_code == 422


FACTS = [{"question": "Le salarié fictif est-il cadre ?", "answer": "Oui"}]


def test_facts_and_passages_are_forwarded_to_solve(client, solved) -> None:
    ok = client.post(
        "/api/v1/tasks",
        json={"question": "Durée de l'essai ?", "facts": FACTS, "passages": [SPLIT]},
        headers=AUTH,
    )
    assert ok.status_code == 200
    assert [(f.question, f.answer) for f in solved[0]["facts"]] == [
        ("Le salarié fictif est-il cadre ?", "Oui")
    ]
    assert list(solved[0]["passages"]) == [SPLIT]


def test_old_clients_send_neither_field(client, solved) -> None:
    ok = client.post("/api/v1/tasks", json={"question": "Durée de l'essai ?"}, headers=AUTH)
    assert ok.status_code == 200
    assert not solved[0]["facts"] and not solved[0]["passages"]


@pytest.mark.parametrize(
    "extra",
    [
        {"facts": FACTS * 13},  # too many facts
        {"facts": [{"question": "Cadre ?", "answer": "  "}]},  # empty answer
        {"facts": [{"question": "Cadre ?", "answer": "x" * 501}]},  # answer too long
        {"facts": [{"question": "Cadre ?", "answer": "Oui", "source": "S1"}]},  # unknown key
        {"passages": ["not-a-passage-id"]},  # bad passage ID
        {"passages": [SPLIT] * 41},  # too many passages
    ],
)
def test_facts_and_passages_are_validated(client, solved, extra) -> None:
    bad = client.post("/api/v1/tasks", json={"question": "Durée ?", **extra}, headers=AUTH)
    assert bad.status_code == 422 and not solved


def test_document_upload_forwards_facts_and_passages(client, solved) -> None:
    files = {"file": ("contrat.txt", b"Article 1. Le contrat fictif.", "text/plain")}
    ok = client.post(
        "/api/v1/tasks/document",
        files=files,
        data={"facts": json.dumps(FACTS), "passages": json.dumps([SPLIT])},
        headers=AUTH,
    )
    assert ok.status_code == 200
    assert solved[0]["facts"][0].answer == "Oui" and list(solved[0]["passages"]) == [SPLIT]
    for field, value in (
        ("facts", "not json"),
        ("facts", json.dumps([{"question": "q", "answer": ""}])),
        ("passages", json.dumps(["bad id"])),
    ):
        bad = client.post("/api/v1/tasks/document", files=files, data={field: value}, headers=AUTH)
        assert bad.status_code == 422, field

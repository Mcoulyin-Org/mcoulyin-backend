"""The trace shapes the UI reads (agent/TRACES.md), pinned key by key for check and draft.

A key renamed or removed here breaks the front end: change TRACES.md and tell P4 in the same PR.
"""

import json

import pytest

from tests.legal_helpers import make_passage_retriever
from tests.test_agent_check import CLASSIFY, DEFECTS, FILES_DIR, TASK, requirements
from tests.test_agent_check import deps as check_deps
from tests.test_agent_draft import BRIEF, KEEP_ALL, PLAN, SELF_CHECK, first_draft, revision
from tests.test_agent_draft import deps as draft_deps
from tests.test_agent_qa import ScriptedLLM
from tests.test_agent_verify import verdict
from workbench.agent import solve

CHECK_STEPS = [
    ("read", {"file", "clauses", "cut"}),
    ("plan", {"doc_type", "domain", "queries", "error"}),
    ("search", {"queries", "hits"}),
    ("search", {"queries", "hits", "filter"}),
    ("plan", {"requirements", "error"}),
    ("check", {"findings", "not_judged", "duties_not_missing", "error"}),
    ("verify", {"dropped", "dropped_requirements", "error"}),
    ("answer", {"doc_type", "cut", "findings"}),
]
DRAFT_STEPS = [
    ("plan", {"doc_type", "parties", "facts", "missing", "queries", "error"}),
    ("search", {"queries", "hits"}),
    ("plan", {"excluded", "error"}),
    ("search", {"queries", "hits", "filter"}),
    ("plan", {"requirements", "error"}),
    ("draft", {"chars", "labels", "error"}),
    ("check", {"findings", "not_judged", "duties_not_missing", "error"}),
    ("draft", {"problems", "error"}),
    ("verify", {"checked", "dropped", "error"}),
    ("answer", {"document", "notes", "missing", "placeholders", "citations", "doc_type"}),
]
REQUIREMENT = {"id", "text", "kind", "passages"}
CHECKED = {"requirement", "status", "clause", "quote", "issue", "fix"}
REPORTED = {
    *("requirement", "status", "rule", "issue", "fix"),
    *("clause", "quote", "citations", "passages"),
}


@pytest.fixture
async def retriever(tmp_path):
    retriever = await make_passage_retriever(tmp_path)
    yield retriever
    await retriever.client.close()


def assert_steps(trace, expected):
    shapes = [(s.kind, set(s.detail)) for s in trace.steps]
    assert shapes == expected
    assert [s.index for s in trace.steps] == list(range(len(expected)))
    json.dumps(trace.model_dump(mode="json"))  # what the API streams must be plain JSON


async def test_a_document_check_trace_has_the_documented_keys(retriever):
    llm = ScriptedLLM(CLASSIFY, requirements, DEFECTS, verdict(True, True, False, True))
    _, trace = await solve(TASK, base_dir=FILES_DIR, deps=check_deps(retriever, llm))

    assert_steps(trace, CHECK_STEPS)
    assert {"id", "title", "page"} == set(trace.steps[0].detail["clauses"][0])
    assert all(set(r) == REQUIREMENT for r in trace.steps[4].detail["requirements"])
    assert {r["kind"] for r in trace.steps[4].detail["requirements"]} <= {"content", "duty"}
    assert all(set(f) == CHECKED for f in trace.steps[5].detail["findings"])
    report = trace.steps[-1].detail["findings"]
    assert report and all(set(f) == REPORTED for f in report)
    assert all(f["clause"] is None or set(f["clause"]) == {"id", "title", "page"} for f in report)
    assert all(set(c) == {"text", "article"} for f in report for c in f["citations"])


async def test_a_draft_trace_has_the_documented_keys(retriever):
    llm = ScriptedLLM(PLAN, KEEP_ALL, requirements, first_draft, SELF_CHECK)
    llm.replies += [revision(llm), verdict(True, True, True, True)]
    _, trace = await solve(BRIEF, deps=draft_deps(retriever, llm))

    assert_steps(trace, DRAFT_STEPS)
    assert all(set(r) == REQUIREMENT for r in trace.steps[4].detail["requirements"])
    assert all(set(c) == {"text", "article"} for c in trace.steps[-1].detail["citations"])

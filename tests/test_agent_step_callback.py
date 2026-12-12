"""``solve(on_step=...)``: the UI's live view of each step, which can never break a task."""

import asyncio

import pytest

from tests.legal_helpers import make_passage_retriever
from tests.test_agent_check import requirements
from tests.test_agent_draft import BRIEF, CLEAN, KEEP_ALL, PLAN, first_draft
from tests.test_agent_qa import ScriptedLLM
from tests.test_agent_verify import verdict
from workbench.agent import AgentDeps, router, solve
from workbench.legal.models import Task, Trace


@pytest.fixture
async def retriever(tmp_path):
    retriever = await make_passage_retriever(tmp_path)
    yield retriever
    await retriever.client.close()


def draft_llm():
    return ScriptedLLM(PLAN, KEEP_ALL, requirements, first_draft, CLEAN, verdict(True, True, True))


def deps(retriever, llm):
    return AgentDeps(retriever=retriever, generator=llm, model="fake/model")


async def test_every_step_is_streamed_in_order_before_solve_returns(retriever):
    seen = []

    async def on_step(step):
        await asyncio.sleep(0)  # a real callback awaits (SSE write)
        seen.append(step)

    record, trace = await solve(BRIEF, deps=deps(retriever, draft_llm()), on_step=on_step)
    assert not record.refused
    assert seen == trace.steps and [s.index for s in seen] == list(range(len(trace.steps)))
    assert seen[-1].kind == "answer" and seen[-1].detail["document"]  # the result is streamed


async def test_the_result_is_the_same_with_or_without_a_callback(retriever):
    async def on_step(step):
        pass

    plain = await solve(BRIEF, deps=deps(retriever, draft_llm()))
    live = await solve(BRIEF, deps=deps(retriever, draft_llm()), on_step=on_step)
    assert live[0] == plain[0]
    assert type(live[1]) is Trace and type(plain[1]) is Trace  # the frozen model, exactly
    strip = {"duration_ms": True, "steps": {"__all__": {"duration_ms"}}}
    assert live[1].model_dump(exclude=strip) == plain[1].model_dump(exclude=strip)


async def test_a_callback_that_raises_is_skipped_and_the_task_carries_on(retriever):
    calls = []

    async def on_step(step):
        calls.append(step.index)
        if step.index % 2 == 0:
            raise RuntimeError("UI bug")

    record, trace = await solve(BRIEF, deps=deps(retriever, draft_llm()), on_step=on_step)
    assert not record.refused and trace.outcome == "answered"
    assert calls == list(range(len(trace.steps)))  # every step still offered


async def test_a_hanging_callback_cannot_hold_the_task(retriever, monkeypatch):
    monkeypatch.setattr(router, "STEP_DRAIN_SECONDS", 0.05)

    async def on_step(step):
        await asyncio.sleep(3600)  # a browser that stopped reading

    record, trace = await asyncio.wait_for(
        solve(BRIEF, deps=deps(retriever, draft_llm()), on_step=on_step), timeout=10
    )
    assert not record.refused and trace.steps[-1].kind == "answer"


async def test_a_cancelled_task_stops_its_delivery(retriever):
    started = asyncio.Event()

    class SlowLLM(ScriptedLLM):
        async def generate(self, system, user):
            started.set()
            await asyncio.sleep(3600)

    async def on_step(step):
        pass

    before = asyncio.all_tasks()
    job = asyncio.create_task(solve(BRIEF, deps=deps(retriever, SlowLLM()), on_step=on_step))
    await started.wait()
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    await asyncio.sleep(0)
    assert asyncio.all_tasks() - before - {asyncio.current_task()} == set()  # nothing leaked


async def test_a_refusal_without_deps_is_streamed_too():
    seen = []

    async def on_step(step):
        seen.append(step.kind)

    record, trace = await solve(Task(id="q", question="Durée d'un CDD ?"), on_step=on_step)
    assert record.refused and seen == ["error"] and trace.outcome == "fallback"

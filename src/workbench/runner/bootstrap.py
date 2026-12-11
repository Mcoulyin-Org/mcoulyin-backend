"""Startup wiring for the runner: PassageRetriever + AI gateway + record/replay (PRD FR-8, §6.3).

Configures ``workbench.agent.configure(AgentDeps(...))`` inside an async context manager and
always cleans up on exit. Missing API keys, missing models, or an unreachable Qdrant never crash
the run: they log a warning and leave the agents unconfigured so ``./run`` still writes a valid,
all-refused ``answers.json`` (PRD FR-8 acceptance #4).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import structlog

from workbench.agent import AgentDeps, configure
from workbench.agent.deps import Generator
from workbench.config import Settings, get_settings
from workbench.legal.models import Passage
from workbench.llm.client import GenerationResult, GenerationUsage
from workbench.llm.providers import answer_providers, build_gateway
from workbench.llm.rewrite import QueryRewriter
from workbench.retrieval.passages import PassageRetriever
from workbench.runner.settings import RunnerSettings

log = structlog.get_logger(__name__)

_DATE_RE = re.compile(r"Today is \d{4}-\d{2}-\d{2}\.")
RecordMode = Literal["record", "replay"]
RetrieverFactory = Callable[[], Awaitable[PassageRetriever]]


def _prompt_hash(model: str, system: str, user: str) -> str:
    masked = _DATE_RE.sub("Today is <date>.", system)
    return hashlib.sha256(f"{model}\n{masked}\n{user}".encode()).hexdigest()


class CallTracker:
    """Count per-call provider/model usage and enforce an optional live LLM call cap."""

    def __init__(self, *, max_calls: int | None = None) -> None:
        self.max_calls = max_calls
        self._reserved = 0
        self.live_calls = 0
        self.calls_by_model: Counter[str] = Counter()

    def try_reserve(self) -> bool:
        if self.max_calls is not None and self._reserved >= self.max_calls:
            return False
        self._reserved += 1
        return True

    def release(self) -> None:
        self._reserved = max(0, self._reserved - 1)

    def settle(self, result: GenerationResult, *, reserved: bool = True) -> None:
        calls = result.usage.llm_calls
        if reserved:
            self._reserved = max(0, self._reserved + calls - 1)
            if calls > 0:
                self.live_calls += calls
        if calls > 0:
            self.calls_by_model[result.model_id] += calls


class MeteredGateway:
    """Wrap any async ``Generator`` with per-call provider/model accounting and optional cap."""

    def __init__(self, inner: Generator, tracker: CallTracker) -> None:
        self.inner = inner
        self.tracker = tracker

    async def generate(self, system: str, user: str) -> GenerationResult:
        if not self.tracker.try_reserve():
            return GenerationResult(None, GenerationUsage(0), "eval_budget")
        try:
            result = await self.inner.generate(system, user)
        except BaseException:
            self.tracker.release()
            raise
        self.tracker.settle(result, reserved=True)
        return result


class RecordingGateway:
    """Wrap any async ``Generator`` with SHA-256 disk record/replay and optional call budget."""

    def __init__(
        self,
        inner: Generator | None,
        store: Path,
        *,
        mode: RecordMode,
        model: str,
        max_calls: int | None = None,
        tracker: CallTracker | None = None,
    ) -> None:
        self.inner = inner
        self.store = store
        self.mode = mode
        self.model = model
        self.tracker = tracker if tracker is not None else CallTracker(max_calls=max_calls)
        self.max_calls = self.tracker.max_calls
        self.replay_hits = 0

    @property
    def live_calls(self) -> int:
        return self.tracker.live_calls

    async def generate(self, system: str, user: str) -> GenerationResult:
        path = self.store / f"{_prompt_hash(self.model, system, user)}.json"
        if self.mode == "replay":
            if not path.is_file():
                return GenerationResult(None, GenerationUsage(0), "replay_miss")
            self.replay_hits += 1
            data = json.loads(path.read_text(encoding="utf-8"))
            result = GenerationResult(
                text=data.get("text"),
                usage=GenerationUsage(**data["usage"]),
                error=data.get("error"),
                provider=data.get("provider"),
                model=data.get("model"),
            )
            self.tracker.settle(result, reserved=False)
            return result
        if self.inner is None:
            return GenerationResult(None, GenerationUsage(0), "not_configured")
        if not self.tracker.try_reserve():
            return GenerationResult(None, GenerationUsage(0), "eval_budget")
        try:
            result = await self.inner.generate(system, user)
        except BaseException:
            self.tracker.release()
            raise
        self.tracker.settle(result, reserved=True)
        if result.ok:
            self.store.mkdir(parents=True, exist_ok=True)
            payload = {
                "text": result.text,
                "usage": {
                    "llm_calls": result.usage.llm_calls,
                    "prompt_tokens": result.usage.prompt_tokens,
                    "completion_tokens": result.usage.completion_tokens,
                },
                "error": result.error,
                "provider": result.provider,
                "model": result.model,
            }
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return result


def _load_passages(path: Path) -> list[Passage]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    out: list[Passage] = []
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(Passage.model_validate_json(line))
    return out


async def _build_retriever(
    *,
    app_settings: Settings,
    collection: str,
    passages_path: Path | None,
    qdrant_url: str | None,
    qdrant_path: Path | None = None,
    qdrant_timeout_s: float = 20.0,
) -> PassageRetriever | None:
    from qdrant_client import AsyncQdrantClient

    from workbench.ingest.settings import get_ingest_settings
    from workbench.retrieval.embed import get_dense_encoder, get_sparse_encoder
    from workbench.retrieval.passages import create_collection, upsert_passages
    from workbench.retrieval.rerank import get_reranker
    from workbench.retrieval.settings import get_retrieval_settings

    ing = get_ingest_settings()
    ret = get_retrieval_settings()
    dense = get_dense_encoder(ing)
    sparse = get_sparse_encoder(ing)
    reranker = get_reranker(ret)

    if passages_path is not None:
        client = AsyncQdrantClient(location=":memory:")
        passages = _load_passages(passages_path)
        await create_collection(client, collection, dense.dim)
        await upsert_passages(client, collection, passages, dense, sparse)
    elif qdrant_path is not None:
        client = AsyncQdrantClient(path=str(qdrant_path))
        if not await client.collection_exists(collection):
            await client.close()
            log.warning("runner_collection_missing", path=str(qdrant_path), collection=collection)
            return None
    else:
        url = qdrant_url or app_settings.qdrant_url
        client = AsyncQdrantClient(url=url, timeout=qdrant_timeout_s, check_compatibility=False)
        if not await client.collection_exists(collection):
            await client.close()
            log.warning("runner_collection_missing", url=url, collection=collection)
            return None

    return PassageRetriever(
        client,
        collection,
        dense=dense,
        sparse=sparse,
        reranker=reranker,
        settings=ret.model_copy(update={"qdrant_collection": collection}),
    )


def _model_label(app_settings: Settings) -> str:
    if app_settings.llm_model.strip():
        return app_settings.llm_model.strip()
    providers = answer_providers(app_settings)
    if providers:
        return f"{providers[0].name}/{providers[0].model}"
    return "replay/cached"


@asynccontextmanager
async def configured_agents(
    *,
    app_settings: Settings | None = None,
    runner_settings: RunnerSettings | None = None,
    passages_path: Path | None = None,
    qdrant_url: str | None = None,
    qdrant_path: Path | None = None,
    collection: str | None = None,
    record_dir: Path | None = None,
    replay_dir: Path | None = None,
    max_llm_calls: int | None = None,
    tracker: CallTracker | None = None,
    generator: Generator | None = None,
    retriever_factory: RetrieverFactory | None = None,
    read_document=None,
) -> AsyncIterator[bool]:
    """Configure ``workbench.agent`` for the duration of a run; yields False if degraded."""
    app_cfg = app_settings or get_settings()
    run_cfg = runner_settings or RunnerSettings()
    target_collection = collection or run_cfg.passages_collection

    if record_dir and replay_dir:
        raise ValueError("pass at most one of record_dir or replay_dir")

    base_gw = generator if generator is not None else build_gateway(app_cfg)
    if base_gw is None and replay_dir is None:
        log.warning("runner_gateway_unconfigured", reason="no LLM provider configured")
        yield False
        return

    model_label = _model_label(app_cfg)
    active_tracker = tracker if tracker is not None else CallTracker(max_calls=max_llm_calls)
    active_gw: Generator
    if replay_dir is not None:
        active_gw = RecordingGateway(
            None, replay_dir, mode="replay", model=model_label, tracker=active_tracker
        )
    elif record_dir is not None:
        active_gw = RecordingGateway(
            base_gw, record_dir, mode="record", model=model_label, tracker=active_tracker
        )
    else:
        assert base_gw is not None
        active_gw = MeteredGateway(base_gw, active_tracker)

    rewrite_gw: Generator | None = None
    rewriter: QueryRewriter | None = None
    if app_cfg.rewrite_enabled:
        rewriter = QueryRewriter(
            timeout_s=app_cfg.rewrite_timeout_s, cache_size=app_cfg.rewrite_cache_size
        )
        raw_rw = base_gw.for_rewrite() if hasattr(base_gw, "for_rewrite") else base_gw
        if replay_dir is not None:
            rewrite_gw = RecordingGateway(
                None,
                replay_dir,
                mode="replay",
                model=f"{model_label}:rewrite",
                tracker=active_tracker,
            )
        elif record_dir is not None:
            rewrite_gw = RecordingGateway(
                raw_rw,
                record_dir,
                mode="record",
                model=f"{model_label}:rewrite",
                tracker=active_tracker,
            )
        elif raw_rw is not None:
            rewrite_gw = MeteredGateway(raw_rw, active_tracker)

    retriever: PassageRetriever | None = None
    try:
        if retriever_factory is not None:
            retriever = await retriever_factory()
        else:
            retriever = await _build_retriever(
                app_settings=app_cfg,
                collection=target_collection,
                passages_path=passages_path,
                qdrant_url=qdrant_url,
                qdrant_path=qdrant_path if qdrant_path is not None else run_cfg.qdrant_path,
                qdrant_timeout_s=run_cfg.qdrant_timeout_s,
            )
    except Exception as exc:
        log.warning("runner_retriever_unavailable", error_type=type(exc).__name__)
        retriever = None

    if retriever is None:
        yield False
        return

    configure(
        AgentDeps(
            retriever=retriever,
            generator=active_gw,
            rewriter=rewriter,
            rewrite_generator=rewrite_gw,
            model=model_label,
            verify=run_cfg.verify,
            read_document=read_document,
        )
    )
    try:
        yield True
    finally:
        configure(None)
        await retriever.client.close()

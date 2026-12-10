"""Build the agents' dependencies from settings, for ``./run`` and the API.

``configure_default()`` is called once at startup. It needs three things, and says which one is
missing otherwise (the agents then refuse every task, so the answer file stays valid):

- an LLM: ``build_gateway`` (``LLM_MODEL=<provider>/<model>``, or the provider keys);
- the passage index: the ``PASSAGES_COLLECTION`` collection (default ``jo_passages``) in Qdrant
  at ``QDRANT_URL``;
- the local models: the bge-m3 dense encoder, BM25 and the reranker under ``MODELS_DIR``.
"""

import asyncio

import structlog
from qdrant_client import AsyncQdrantClient

from workbench.agent.deps import AgentDeps, configure
from workbench.config import Settings, get_settings
from workbench.ingest.settings import get_ingest_settings
from workbench.llm.providers import answer_providers, build_gateway
from workbench.llm.rewrite import QueryRewriter
from workbench.retrieval.embed import get_dense_encoder, get_sparse_encoder
from workbench.retrieval.passages import PassageRetriever
from workbench.retrieval.rerank import get_reranker
from workbench.retrieval.settings import get_retrieval_settings

log = structlog.get_logger(__name__)


async def build_default_deps(
    settings: Settings | None = None, *, client: AsyncQdrantClient | None = None
) -> tuple[AgentDeps | None, str]:
    """The agents' dependencies, or None and the reason they could not be built."""
    cfg = settings or get_settings()
    generator = build_gateway(cfg)
    if generator is None:
        return None, "no LLM configured: set LLM_MODEL=<provider>/<model> or a provider key"
    retrieval = get_retrieval_settings()
    collection = retrieval.passages_collection
    client = client or AsyncQdrantClient(url=cfg.qdrant_url, check_compatibility=False)
    try:
        found = await client.collection_exists(collection)
    except Exception as exc:  # Qdrant down or unreachable
        return None, f"Qdrant unreachable at {cfg.qdrant_url}: {type(exc).__name__}"
    if not found:
        return None, f"passage collection {collection!r} not found in Qdrant at {cfg.qdrant_url}"
    ingest = get_ingest_settings()
    try:
        dense = await asyncio.to_thread(get_dense_encoder, ingest)
        sparse = await asyncio.to_thread(get_sparse_encoder, ingest)
        reranker = await asyncio.to_thread(get_reranker, retrieval)
    except Exception as exc:  # model files missing or corrupt
        return None, f"local models not loaded from {ingest.models_dir}: {type(exc).__name__}"
    retriever = PassageRetriever(
        client,
        collection,
        dense=dense,
        sparse=sparse,
        reranker=reranker,
        settings=retrieval.model_copy(update={"qdrant_collection": collection}),
    )
    providers = answer_providers(cfg)
    model = cfg.llm_model or f"{providers[0].name}/{providers[0].model}"
    deps = AgentDeps(
        retriever=retriever,
        generator=generator,
        rewriter=QueryRewriter(timeout_s=cfg.rewrite_timeout_s) if cfg.rewrite_enabled else None,
        rewrite_generator=generator.for_rewrite(),
        model=model,
    )
    return deps, f"ready: {model}, collection {collection!r}"


async def configure_default(settings: Settings | None = None) -> AgentDeps | None:
    """Build the default dependencies and make ``solve`` use them; None if they are missing."""
    deps, reason = await build_default_deps(settings)
    configure(deps)
    if deps is None:
        log.warning("agent.not_configured", reason=reason)
    else:
        log.info("agent.configured", detail=reason)
    return deps

"""Gazette passages in Qdrant: the collection layout, the writes, and the agents' retrieval.

One point per ``Passage`` (PRD §4.1). The payload is the passage itself
(``Passage.model_dump(mode="json")``), so a hit is read back as a validated ``Passage`` with its
metadata (text, article, pages, URL) intact all the way to the answer layer. The point id is
``uuid5(NAMESPACE, passage_id)``: stable across rebuilds, and a passage ID is a direct lookup.

The corpus build writes with ``create_collection`` + ``upsert_passages``. The agents read with
``PassageRetriever``: the same hybrid stack as the upload search (bge-m3 dense + BM25 fused by
RRF, then the cross-encoder), with payload filters, whole-article expansion and FR↔AR twins.
Uploaded documents keep their own path (``search.py``, ``backend.py``).
"""

import asyncio
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from uuid import uuid5

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from workbench.ingest.identity import NAMESPACE
from workbench.legal.models import Language, Passage
from workbench.retrieval.embed import DenseEncoder, SparseEncoder
from workbench.retrieval.rerank import Reranker
from workbench.retrieval.rerank import passage as rerank_text
from workbench.retrieval.settings import RetrievalSettings
from workbench.retrieval.store import DENSE, SPARSE, guard

# Payload indexes (PRD §4.1): what the agents filter on.
KEYWORD_FIELDS = ("language", "edition", "text_type", "text_key", "article", "amends")
INTEGER_FIELDS = ("issue_year", "issue_number", "part")

SEARCH_TOP_K = 30  # fused candidates per search (PRD FR-3)
RERANK_TOP_K = 30  # candidates the cross-encoder scores
RERANK_TOP_N = 8  # passages kept after reranking


def point_id(passage_id: str) -> str:
    """The Qdrant point id of a passage: the same on every rebuild."""
    return str(uuid5(NAMESPACE, passage_id))


def to_payload(passage: Passage) -> dict:
    return passage.model_dump(mode="json")


def from_payload(payload: dict) -> Passage:
    return Passage.model_validate(payload)


async def create_collection(client: AsyncQdrantClient, name: str, dim: int) -> None:
    """(Re)create the passage collection: named dense + BM25 vectors and the payload indexes."""
    async with guard("collection create"):
        if await client.collection_exists(name):
            await client.delete_collection(name)
        await client.create_collection(
            name,
            vectors_config={DENSE: qm.VectorParams(size=dim, distance=qm.Distance.COSINE)},
            sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )
        with warnings.catch_warnings():  # local (test) mode ignores payload indexes
            warnings.simplefilter("ignore", UserWarning)
            for field in KEYWORD_FIELDS:
                await client.create_payload_index(name, field, qm.PayloadSchemaType.KEYWORD)
            for field in INTEGER_FIELDS:
                await client.create_payload_index(name, field, qm.PayloadSchemaType.INTEGER)


async def upsert_passages(
    client: AsyncQdrantClient,
    name: str,
    passages: Sequence[Passage],
    dense: DenseEncoder,
    sparse: SparseEncoder,
    *,
    batch: int = 64,
) -> int:
    """Embed each passage's ``embed_text`` and write it; returns how many were written.

    Idempotent: a passage ID always maps to the same point, so a re-run overwrites.
    """
    for start in range(0, len(passages), batch):
        chunk = passages[start : start + batch]
        texts = [p.embed_text for p in chunk]
        dense_vectors = await asyncio.to_thread(dense.embed_documents, texts)
        sparse_vectors = await asyncio.to_thread(sparse.embed_documents, texts)
        points = [
            qm.PointStruct(
                id=point_id(p.passage_id),
                vector={DENSE: d, SPARSE: s},
                payload=to_payload(p),
            )
            for p, d, s in zip(chunk, dense_vectors, sparse_vectors, strict=True)
        ]
        async with guard("upsert"):
            await client.upsert(name, points, wait=True)
    return len(passages)


@dataclass(frozen=True)
class PassageFilter:
    """Restrict a search. Each field left empty means no restriction on it."""

    language: Language | None = None
    text_types: tuple[str, ...] = ()
    text_keys: tuple[str, ...] = ()
    issue_years: tuple[int, ...] = ()
    # With text_keys: also the texts that amend them (their passages list them in ``amends``),
    # so a search in a named text sees its later versions.
    amending: bool = False

    def conditions(self) -> list[qm.Condition]:
        out: list[qm.Condition] = []
        if self.language:
            out.append(qm.FieldCondition(key="language", match=qm.MatchValue(value=self.language)))
        for key, values in (("text_type", self.text_types), ("issue_year", self.issue_years)):
            if values:
                out.append(qm.FieldCondition(key=key, match=qm.MatchAny(any=list(values))))
        if self.text_keys:
            named = qm.FieldCondition(key="text_key", match=qm.MatchAny(any=list(self.text_keys)))
            if self.amending:
                amends = qm.FieldCondition(
                    key="amends", match=qm.MatchAny(any=list(self.text_keys))
                )
                out.append(qm.Filter(should=[named, amends]))
            else:
                out.append(named)
        return out


@dataclass(frozen=True)
class PassageHit:
    passage: Passage
    score: float  # cross-encoder score after rerank; the fused score before
    fused_rank: int


def _filter(base: PassageFilter | None, language: str | None = None) -> qm.Filter | None:
    conditions = base.conditions() if base else []
    if language:
        conditions.append(qm.FieldCondition(key="language", match=qm.MatchValue(value=language)))
    return qm.Filter(must=conditions) if conditions else None


class PassageRetriever:
    """Search, rerank and expand gazette passages. No LLM call here."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        collection: str,
        *,
        dense: DenseEncoder,
        sparse: SparseEncoder,
        reranker: Reranker,
        settings: RetrievalSettings,
    ) -> None:
        self.client = client
        self.collection = collection
        self.dense = dense
        self.sparse = sparse
        self.reranker = reranker
        self.settings = settings
        self._rerank_lock = asyncio.Lock()  # one ONNX session: one rerank at a time

    async def search(
        self,
        query: str,
        *,
        arms: Sequence[tuple[str, Language | None]] = (),
        where: PassageFilter | None = None,
        limit: int = SEARCH_TOP_K,
    ) -> list[PassageHit]:
        """Fused hybrid candidates, best first, not reranked.

        ``query`` feeds a dense and a BM25 arm over every passage. Each ``arms`` entry (a
        rewrite or a translation) adds a dense arm, over passages of its language if given,
        and its words join the BM25 query.
        """
        s = self.settings
        dense = await asyncio.to_thread(self.dense.embed_query, query)
        bm25_text = "\n".join([query, *(text for text, _ in arms)])
        sparse = await asyncio.to_thread(self.sparse.embed_query, bm25_text)
        flt = _filter(where)
        prefetch = [
            qm.Prefetch(query=dense, using=DENSE, limit=s.prefetch_limit, filter=flt),
            qm.Prefetch(query=sparse, using=SPARSE, limit=s.prefetch_limit, filter=flt),
        ]
        for text, language in arms:
            vector = await asyncio.to_thread(self.dense.embed_query, text)
            arm_filter = _filter(where, language)
            prefetch.append(
                qm.Prefetch(query=vector, using=DENSE, limit=s.prefetch_limit, filter=arm_filter)
            )
        weights = None
        if s.dense_weight != s.sparse_weight:  # every arm after the BM25 one is dense
            weights = [s.dense_weight, s.sparse_weight] + [s.dense_weight] * len(arms)
        async with guard("passage search"):
            response = await self.client.query_points(
                self.collection,
                prefetch=prefetch,
                query=qm.RrfQuery(rrf=qm.Rrf(k=s.rrf_k, weights=weights)),
                query_filter=flt,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        return [
            PassageHit(from_payload(p.payload or {}), float(p.score or 0.0), rank)
            for rank, p in enumerate(response.points)
        ]

    async def rerank(
        self, query: str, hits: Sequence[PassageHit], *, top_n: int = RERANK_TOP_N
    ) -> list[PassageHit]:
        """The ``top_n`` best hits by cross-encoder score (tie: better fused rank)."""
        hits = list(hits[:RERANK_TOP_K])
        if not hits:
            return []
        texts = [
            rerank_text(
                (self.settings.rerank_title and h.passage.text_title) or h.passage.citation_text,
                (*h.passage.section_path, h.passage.article_label),
                h.passage.text,
            )
            for h in hits
        ]
        async with self._rerank_lock:
            scores = await asyncio.to_thread(self.reranker.score, query, texts)
        ranked = sorted(
            (
                PassageHit(h.passage, float(score), h.fused_rank)
                for h, score in zip(hits, scores, strict=True)
            ),
            key=lambda h: (-h.score, h.fused_rank),
        )
        return ranked[:top_n]

    async def retrieve(
        self,
        query: str,
        *,
        arms: Sequence[tuple[str, Language | None]] = (),
        where: PassageFilter | None = None,
        top_n: int = RERANK_TOP_N,
    ) -> list[PassageHit]:
        """Search, then rerank against ``query``: the agents' one-call retrieval."""
        return await self.rerank(
            query, await self.search(query, arms=arms, where=where), top_n=top_n
        )

    async def get(self, passage_ids: Iterable[str]) -> dict[str, Passage]:
        """Passages by ID; IDs not in the index are left out."""
        ids = list(dict.fromkeys(passage_ids))
        if not ids:
            return {}
        async with guard("passage get"):
            records = await self.client.retrieve(
                self.collection, [point_id(i) for i in ids], with_payload=True
            )
        found = {(p := from_payload(r.payload or {})).passage_id: p for r in records}
        return {i: found[i] for i in ids if i in found}

    async def article(self, passage: Passage) -> list[Passage]:
        """Every part of ``passage``'s article in the same issue and edition, in order."""
        if passage.part_count == 1:
            return [passage]
        must = [
            qm.FieldCondition(key="edition", match=qm.MatchValue(value=passage.edition)),
            qm.FieldCondition(key="issue_year", match=qm.MatchValue(value=passage.issue_year)),
            qm.FieldCondition(key="issue_number", match=qm.MatchValue(value=passage.issue_number)),
            qm.FieldCondition(key="text_key", match=qm.MatchValue(value=passage.text_key)),
        ]
        if passage.article is None:
            must.append(qm.IsNullCondition(is_null=qm.PayloadField(key="article")))
        else:
            must.append(
                qm.FieldCondition(key="article", match=qm.MatchValue(value=passage.article))
            )
        async with guard("article expand"):
            records, _ = await self.client.scroll(
                self.collection,
                scroll_filter=qm.Filter(must=must),
                limit=passage.part_count + 4,
                with_payload=True,
                with_vectors=False,
            )
        # Same article key (pre / annexN / body share article=None): keep the right one.
        prefix = passage.passage_id.rsplit(".", 1)[0] + "."
        parts = [from_payload(r.payload or {}) for r in records]
        parts = [p for p in parts if p.passage_id.startswith(prefix)]
        return sorted(parts, key=lambda p: p.part) or [passage]

    async def lookup(
        self,
        text_keys: Sequence[str],
        articles: Sequence[str],
        language: Language | None = None,
        limit: int = 16,
    ) -> list[Passage]:
        """The named articles of the named texts, every part, without a search.

        For a question like "que prévoit l'article 16 du décret exécutif n° 19-379": the
        article is fetched by its metadata, so a long text whose articles all share the same
        words cannot bury it. Newest issue first (an amended text's latest version), then
        article and part order.
        """
        if not text_keys or not articles:
            return []
        where = PassageFilter(language=language, text_keys=tuple(text_keys))
        must = [
            *where.conditions(),
            qm.FieldCondition(key="article", match=qm.MatchAny(any=list(articles))),
        ]
        async with guard("article lookup"):
            records, _ = await self.client.scroll(
                self.collection,
                scroll_filter=qm.Filter(must=must),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        order = {a: i for i, a in enumerate(articles)}
        found = [from_payload(r.payload or {}) for r in records]
        return sorted(
            found,
            key=lambda x: (-x.issue_year, -x.issue_number, order.get(x.article or "", 0), x.part),
        )

    async def amendments(
        self, text_keys: Sequence[str], language: Language | None = None, limit: int = 64
    ) -> list[Passage]:
        """Passages of the texts that amend ``text_keys``, newest issue first."""
        if not text_keys:
            return []
        must: list[qm.Condition] = [
            qm.FieldCondition(key="amends", match=qm.MatchAny(any=list(text_keys)))
        ]
        if language:
            must.append(qm.FieldCondition(key="language", match=qm.MatchValue(value=language)))
        async with guard("amendment lookup"):
            records, _ = await self.client.scroll(
                self.collection,
                scroll_filter=qm.Filter(must=must),
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        found = [from_payload(r.payload or {}) for r in records]
        return sorted(found, key=lambda x: (-x.issue_year, -x.issue_number, x.passage_id))

    async def expand(self, hits: Sequence[PassageHit]) -> list[Passage]:
        """The hits' whole articles, in hit order, each part once (PRD FR-3)."""
        out: dict[str, Passage] = {}
        for hit in hits:
            for part in await self.article(hit.passage):
                out.setdefault(part.passage_id, part)
        return list(out.values())

    async def twins(self, passages: Iterable[Passage]) -> dict[str, Passage]:
        """The other edition's version of each passage that has one, keyed by twin ID."""
        return await self.get(p.twin_id for p in passages if p.twin_id)

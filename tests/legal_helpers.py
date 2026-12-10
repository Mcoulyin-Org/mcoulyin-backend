"""The fictional gazette in ``fixtures/legal/passages.jsonl``, loaded as ``Passage`` models."""

from functools import cache
from pathlib import Path

from workbench.legal.models import Passage

PASSAGES_JSONL = Path(__file__).resolve().parent / "fixtures" / "legal" / "passages.jsonl"


@cache
def fixture_passages() -> tuple[Passage, ...]:
    """Every fixture passage, FR edition first, in file order."""
    lines = PASSAGES_JSONL.read_text(encoding="utf-8").splitlines()
    return tuple(Passage.model_validate_json(line) for line in lines if line.strip())


def passage(passage_id: str) -> Passage:
    """One fixture passage by ID; KeyError if it isn't in the fixture."""
    by_id = {p.passage_id: p for p in fixture_passages()}
    return by_id[passage_id]


async def make_passage_retriever(tmp_path: Path, collection: str = "passages_test"):
    """The fixture indexed in an in-memory Qdrant: hash dense vectors, real BM25, the
    word-overlap reranker. Close ``retriever.client`` when done."""
    from qdrant_client import AsyncQdrantClient

    from tests.pipeline_helpers import FakeDenseEncoder, write_stopwords
    from tests.retrieval_helpers import FakeReranker
    from workbench.retrieval.embed import Bm25SparseEncoder
    from workbench.retrieval.passages import PassageRetriever, create_collection, upsert_passages
    from workbench.retrieval.settings import RetrievalSettings

    dense = FakeDenseEncoder()
    sparse = Bm25SparseEncoder(tmp_path / "bm25", expected=write_stopwords(tmp_path / "bm25"))
    client = AsyncQdrantClient(location=":memory:")
    await create_collection(client, collection, dense.dim)
    await upsert_passages(client, collection, fixture_passages(), dense, sparse)
    return PassageRetriever(
        client,
        collection,
        dense=dense,
        sparse=sparse,
        reranker=FakeReranker(),
        settings=RetrievalSettings(qdrant_collection=collection),
    )

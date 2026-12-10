import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient

from tests.legal_helpers import fixture_passages
from tests.pipeline_helpers import FakeDenseEncoder, write_stopwords
from workbench.retrieval.embed import Bm25SparseEncoder

_INDEX_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "jo_index.py"
_idx_spec = importlib.util.spec_from_file_location("jo_index_script", _INDEX_SCRIPT)
ji = importlib.util.module_from_spec(_idx_spec)
sys.modules[_idx_spec.name] = ji
_idx_spec.loader.exec_module(ji)

_BENCH_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "jo_bench_embed.py"
_bench_spec = importlib.util.spec_from_file_location("jo_bench_embed_script", _BENCH_SCRIPT)
jb = importlib.util.module_from_spec(_bench_spec)
sys.modules[_bench_spec.name] = jb
_bench_spec.loader.exec_module(jb)


def _write_jsonl(path: Path, passages) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(p.model_dump(mode="json"), ensure_ascii=False) + "\n" for p in passages),
        encoding="utf-8",
    )


def test_filter_priority_and_skip_nominations() -> None:
    passages = list(fixture_passages())
    base = passages[0]
    nomination = base.model_copy(
        update={
            "passage_id": "f2025090.dp-20251113-1.body.0",
            "text_type": "decret_presidentiel",
            "text_number": None,
            "article": None,
        }
    )
    assert ji.is_nomination_body(nomination)
    assert not ji.is_nomination_body(base)

    filtered = ji.filter_and_sort_passages(
        [*passages, nomination], skip_nominations=True, priority_first=True
    )
    assert all(p.passage_id != nomination.passage_id for p in filtered)
    priorities = [ji.TEXT_TYPE_PRIORITY[p.text_type] for p in filtered]
    assert priorities == sorted(priorities)


def test_vector_cache_roundtrip_and_invalidation(tmp_path: Path) -> None:
    ids = ["f2020001.dex-19-379.art1.0", "f2020001.dex-19-379.art2.0"]
    vecs = np.asarray([[0.6, 0.8, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    ji.save_cached_vectors(
        tmp_path, "F2020001", vecs, model="BAAI/bge-m3", backend="torch", passage_ids=ids
    )
    loaded = ji.load_cached_vectors(tmp_path, "F2020001", model="BAAI/bge-m3", passage_ids=ids)
    assert loaded is not None
    assert loaded.shape == (2, 4)
    assert np.allclose(loaded, vecs, atol=1e-3)

    # Model or passage-ID mismatch invalidates the cache safely.
    assert (
        ji.load_cached_vectors(
            tmp_path, "F2020001", model="microsoft/harrier-oss-v1-0.6b", passage_ids=ids
        )
        is None
    )
    assert (
        ji.load_cached_vectors(tmp_path, "F2020001", model="BAAI/bge-m3", passage_ids=ids[:1])
        is None
    )


def test_cosine_drift_stats() -> None:
    a = np.asarray([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32)
    b = np.asarray([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32)
    stats = ji.cosine_drift_stats(a, b)
    assert stats["n"] == 2
    assert stats["min"] == pytest.approx(1.0)
    assert stats["mean"] == pytest.approx(1.0)


async def test_run_index_caches_vectors_and_resumes_from_cache(tmp_path: Path) -> None:
    passages = list(fixture_passages())
    src = tmp_path / "passages" / "F2025090.jsonl"
    _write_jsonl(src, passages)

    bm25_dir = tmp_path / "bm25"
    sparse = Bm25SparseEncoder(bm25_dir, expected=write_stopwords(bm25_dir))
    dense = FakeDenseEncoder()
    client = AsyncQdrantClient(location=":memory:")
    try:
        first = await ji.run_index(
            passages_path=src.parent,
            cache_root=tmp_path / "vectors",
            model="BAAI/bge-m3",
            backend="onnx",
            device="cpu",
            models_dir=tmp_path,
            collection="jo_test",
            qdrant_url=None,
            qdrant_path=None,
            recreate=True,
            embed_only=False,
            from_cache=False,
            years=None,
            editions=None,
            skip_nominations=False,
            priority_first=False,
            batch_size=16,
            upsert_batch=16,
            threads=2,
            max_length=512,
            store_dtype="fp16",
            verify_onnx_drift=0,
            dense_override=dense,
            sparse_override=sparse,
            client_override=client,
        )
        assert first.files_embedded == 1
        assert first.files_cached == 0
        assert first.passages_upserted == len(passages)
        assert (await client.count("jo_test", exact=True)).count == len(passages)

        # Second run with --from-cache and NO dense encoder succeeds using the cached .npy vectors.
        second = await ji.run_index(
            passages_path=src.parent,
            cache_root=tmp_path / "vectors",
            model="BAAI/bge-m3",
            backend="onnx",
            device="cpu",
            models_dir=tmp_path,
            collection="jo_test",
            qdrant_url=None,
            qdrant_path=None,
            recreate=False,
            embed_only=False,
            from_cache=True,
            years=None,
            editions=None,
            skip_nominations=False,
            priority_first=False,
            batch_size=16,
            upsert_batch=16,
            threads=2,
            max_length=512,
            store_dtype="fp16",
            verify_onnx_drift=0,
            dense_override=None,
            sparse_override=sparse,
            client_override=client,
        )
        assert second.files_cached == 1
        assert second.files_embedded == 0
        assert (await client.count("jo_test", exact=True)).count == len(passages)
    finally:
        await client.close()


def test_bench_rrf_and_bm25_helpers(tmp_path: Path) -> None:
    passages = list(fixture_passages())
    bm25_dir = tmp_path / "bm25"
    sparse = Bm25SparseEncoder(bm25_dir, expected=write_stopwords(bm25_dir))
    bm25 = jb.InMemoryBM25(passages, sparse)
    hits = bm25.rank("durée maximale du contrat à durée déterminée")
    assert hits
    top_ids = {passages[i].passage_id for i in hits[:2]}
    assert "f2025090.dex-25-9002.art3.0" in top_ids
    fused = jb.rrf_fuse([hits, hits], k=2)
    assert fused[0] == hits[0]

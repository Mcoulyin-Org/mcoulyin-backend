"""Index gazette passages into Qdrant with resumable .npy dense vector caching (PRD §5, §7).

    uv run python scripts/jo_index.py --passages data/fixtures/passages_20.jsonl \\
        --qdrant-path data/qdrant
    uv run python scripts/jo_index.py --model BAAI/bge-m3 --backend torch --device cuda --embed-only
    uv run python scripts/jo_index.py --model microsoft/harrier-oss-v1-0.6b \\
        --from-cache --qdrant-url http://localhost:6333

Reads ``data/passages/*.jsonl`` (or a single ``.jsonl`` file), computes dense embeddings once per
source file and caches them atomically under ``data/vectors/{model_slug}/{stem}.npy`` (+ metadata
JSON) so re-indexing Qdrant or resuming after interruption never re-embeds.

Supports three dense backends (no extra dependencies required for ``onnx``):
- ``onnx``  : pinned ONNX Runtime encoder from ``workbench.retrieval.embed`` (CPU or CUDA EP)
- ``torch`` : batched FP16/BF16 CUDA inference via ``torch`` + ``transformers`` (lazy import)
- ``st``    : batched CUDA inference via ``sentence-transformers`` (lazy import; handles extra
              projection heads such as ``google/embeddinggemma-300m``)
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from workbench.legal.models import Passage
from workbench.retrieval.embed import Bm25SparseEncoder, DenseEncoder, OnnxDenseEncoder
from workbench.retrieval.passages import create_collection, point_id, to_payload
from workbench.retrieval.registry import DEFAULT_EMBEDDER, EMBEDDERS, EmbedderSpec
from workbench.retrieval.store import DENSE, SPARSE, guard

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("jo_scrape", ROOT / "scripts" / "jo_scrape.py")
jo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = jo
_spec.loader.exec_module(jo)

# Legal hierarchy for --priority-first ordering (PRD §7).
TEXT_TYPE_PRIORITY: dict[str, int] = {
    "loi_organique": 0,
    "loi": 1,
    "ordonnance": 2,
    "decret_presidentiel": 3,
    "decret_executif": 4,
    "decret_legislatif": 5,
    "arrete_interministeriel": 6,
    "arrete": 7,
    "decision": 8,
    "avis": 9,
    "rectificatif": 10,
    "autre": 11,
}

# Known Hugging Face pooling/prefix configs for --backend torch / st (superset of EMBEDDERS).
HF_MODEL_PRESETS: dict[str, dict[str, object]] = {
    "BAAI/bge-m3": {"pooling": "cls", "query_prefix": "", "passage_prefix": "", "dim": 1024},
    "microsoft/harrier-oss-v1-0.6b": {
        "pooling": "last",
        "query_prefix": (
            "Instruct: Given a web search query, retrieve relevant passages that answer "
            "the query\nQuery: "
        ),
        "passage_prefix": "",
        "dim": 1024,
    },
    "Qwen/Qwen3-Embedding-0.6B": {
        "pooling": "last",
        "query_prefix": (
            "Instruct: Given a web search query, retrieve relevant passages that answer "
            "the query\nQuery: "
        ),
        "passage_prefix": "",
        "dim": 1024,
    },
    "ibm-granite/granite-embedding-311m-multilingual-r2": {
        "pooling": "cls",
        "query_prefix": "",
        "passage_prefix": "",
        "dim": 768,
    },
    "google/embeddinggemma-300m": {
        "pooling": "mean",
        "query_prefix": "task: search result | query: ",
        "passage_prefix": "title: none | text: ",
        "dim": 768,
    },
    "intfloat/multilingual-e5-small": {
        "pooling": "mean",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "dim": 384,
    },
}

_STEM_RE = re.compile(r"^([FA])(\d{4})(\d{3})$")


def model_slug(model: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model).strip("_").lower()


def is_nomination_body(passage: Passage) -> bool:
    """True for unnumbered body-only passages (typically individual nomination decrees, PRD §7)."""
    if passage.text_number is not None or passage.article is not None:
        return False
    parts = passage.passage_id.split(".")
    return len(parts) == 4 and parts[2] == "body"


def filter_and_sort_passages(
    passages: Sequence[Passage],
    *,
    years: set[int] | None = None,
    editions: set[str] | None = None,
    skip_nominations: bool = False,
    priority_first: bool = False,
) -> list[Passage]:
    out = [
        p
        for p in passages
        if (years is None or p.issue_year in years)
        and (editions is None or p.edition in editions)
        and (not skip_nominations or not is_nomination_body(p))
    ]
    if priority_first:
        out.sort(
            key=lambda p: (
                TEXT_TYPE_PRIORITY.get(p.text_type, 99),
                -p.issue_year,
                -p.issue_number,
                p.passage_id,
            )
        )
    return out


def discover_passage_files(
    source: Path, *, years: set[int] | None = None, editions: set[str] | None = None
) -> list[Path]:
    if source.is_file():
        return [source]
    files = sorted(source.glob("*.jsonl"))
    selected: list[Path] = []
    for path in files:
        m = _STEM_RE.match(path.stem)
        if m:
            ed, yr = m.group(1), int(m.group(2))
            if editions is not None and ed not in editions:
                continue
            if years is not None and yr not in years:
                continue
        selected.append(path)
    return selected


def load_passages_file(path: Path) -> list[Passage]:
    return [
        Passage.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# --- Vector cache (.npy + .meta.json) --------------------------------------------------------


def cache_paths(cache_dir: Path, stem: str) -> tuple[Path, Path]:
    return cache_dir / f"{stem}.npy", cache_dir / f"{stem}.meta.json"


def load_cached_vectors(
    cache_dir: Path, stem: str, *, model: str, passage_ids: Sequence[str]
) -> np.ndarray | None:
    vec_path, meta_path = cache_paths(cache_dir, stem)
    if not (vec_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if meta.get("model") != model or meta.get("passage_ids") != list(passage_ids):
        return None
    arr = np.load(vec_path)
    if arr.ndim != 2 or arr.shape[0] != len(passage_ids):
        return None
    if meta.get("dim") and arr.shape[1] != meta["dim"]:
        return None
    return np.asarray(arr, dtype=np.float32)


def save_cached_vectors(
    cache_dir: Path,
    stem: str,
    vectors: np.ndarray,
    *,
    model: str,
    backend: str,
    passage_ids: Sequence[str],
    store_dtype: Literal["fp16", "fp32"] = "fp16",
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    vec_path, meta_path = cache_paths(cache_dir, stem)
    arr = np.asarray(vectors, dtype=np.float16 if store_dtype == "fp16" else np.float32)
    tmp_vec = vec_path.with_name(f"{vec_path.stem}.tmp.npy")
    np.save(tmp_vec, arr)
    os.replace(tmp_vec, vec_path)
    meta = {
        "model": model,
        "backend": backend,
        "dim": int(arr.shape[1]) if arr.ndim == 2 else 0,
        "count": len(passage_ids),
        "dtype": store_dtype,
        "passage_ids": list(passage_ids),
    }
    tmp_meta = meta_path.with_suffix(".tmp")
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_meta, meta_path)


def cosine_drift_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Cosine similarity distribution between two L2-normalized vector matrices of equal shape."""
    a32 = np.asarray(a, dtype=np.float32)
    b32 = np.asarray(b, dtype=np.float32)
    a_norm = a32 / np.maximum(np.linalg.norm(a32, axis=1, keepdims=True), 1e-12)
    b_norm = b32 / np.maximum(np.linalg.norm(b32, axis=1, keepdims=True), 1e-12)
    sims = np.sum(a_norm * b_norm, axis=1)
    return {
        "n": int(sims.shape[0]),
        "min": float(np.min(sims)),
        "p5": float(np.percentile(sims, 5)),
        "mean": float(np.mean(sims)),
    }


# --- Dense encoder factories (ONNX / Torch GPU / SentenceTransformers) -------------------------


def _model_preset(model: str) -> dict[str, object]:
    if model in HF_MODEL_PRESETS:
        return dict(HF_MODEL_PRESETS[model])
    if model in EMBEDDERS:
        spec = EMBEDDERS[model]
        return {
            "pooling": spec.pooling,
            "query_prefix": spec.query_prefix,
            "passage_prefix": spec.passage_prefix,
            "dim": spec.dim,
        }
    return {"pooling": "mean", "query_prefix": "", "passage_prefix": "", "dim": 0}


class TorchDenseEncoder:
    """Batched PyTorch + Hugging Face encoder for fast FP16/BF16 GPU indexing."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cuda",
        batch_size: int = 32,
        max_length: int = 512,
        pooling: str | None = None,
        query_prefix: str | None = None,
        passage_prefix: str | None = None,
        dtype: str = "fp16",
    ) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "--backend torch requires torch and transformers on this machine "
                "(e.g. uv pip install torch transformers)"
            ) from exc

        preset = _model_preset(model_name)
        self._torch = torch
        self._pooling = pooling or str(preset["pooling"])
        self._query_prefix = str(preset["query_prefix"]) if query_prefix is None else query_prefix
        self._passage_prefix = (
            str(preset["passage_prefix"]) if passage_prefix is None else passage_prefix
        )
        self._batch_size = batch_size
        self._max_length = max_length
        self._device = device
        torch_dtype = (
            torch.bfloat16
            if dtype == "bf16"
            else (torch.float16 if dtype == "fp16" and device.startswith("cuda") else torch.float32)
        )
        self._tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        if self._pooling == "last":
            self._tokenizer.padding_side = "left"
            if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModel.from_pretrained(
            model_name, torch_dtype=torch_dtype, trust_remote_code=True
        ).to(device)
        self._model.eval()
        self._dim = int(getattr(self._model.config, "hidden_size", preset.get("dim", 0)))
        self._fingerprint = f"torch:{model_name}:{dtype}"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        torch = self._torch
        out: list[np.ndarray] = []
        eos = self._tokenizer.eos_token
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            if self._pooling == "last" and eos:
                batch = [t if t.endswith(eos) else t + eos for t in batch]
            enc = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="pt",
            ).to(self._device)
            with torch.inference_mode():
                model_out = self._model(**enc)
                hidden = model_out.last_hidden_state.float()
                if self._pooling == "last":
                    pooled = hidden[:, -1]
                elif self._pooling == "mean":
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                else:
                    pooled = hidden[:, 0]
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                out.append(pooled.cpu().numpy())
        return np.vstack(out).tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        prefixed = [self._passage_prefix + t for t in texts]
        return self._encode(prefixed)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self._query_prefix + text])[0]


class SentenceTransformersDenseEncoder:
    """Batched SentenceTransformers encoder (handles extra heads like EmbeddingGemma)."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cuda",
        batch_size: int = 32,
        max_length: int = 512,
        query_prefix: str | None = None,
        passage_prefix: str | None = None,
    ) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "--backend st requires sentence-transformers on this machine "
                "(e.g. uv pip install sentence-transformers)"
            ) from exc

        preset = _model_preset(model_name)
        self._query_prefix = str(preset["query_prefix"]) if query_prefix is None else query_prefix
        self._passage_prefix = (
            str(preset["passage_prefix"]) if passage_prefix is None else passage_prefix
        )
        self._batch_size = batch_size
        kwargs: dict[str, object] = {"trust_remote_code": True}
        if device.startswith("cuda"):
            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        self._model = SentenceTransformer(model_name, device=device, **kwargs)
        self._model.max_seq_length = max_length
        self._dim = int(self._model.get_sentence_embedding_dimension() or preset.get("dim", 0))
        self._fingerprint = f"st:{model_name}"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        prefixed = [self._passage_prefix + t for t in texts]
        vecs = self._model.encode(
            prefixed,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode(
            [self._query_prefix + text],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32).tolist()


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    try:
        import onnxruntime as ort

        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def build_onnx_encoder(
    model: str, models_dir: Path, *, device: str, threads: int, max_length: int
) -> OnnxDenseEncoder:
    if model not in EMBEDDERS:
        known = ", ".join(sorted(EMBEDDERS))
        raise ValueError(f"ONNX backend requires a registered model ({known}); got {model!r}")
    spec: EmbedderSpec = EMBEDDERS[model]
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device.startswith("cuda")
        else ["CPUExecutionProvider"]
    )
    candidates = [models_dir / f"embedder-{model_slug(model)}", models_dir / "embedder"]
    model_dir = next((c for c in candidates if (c / spec.onnx_file).is_file()), candidates[-1])
    return OnnxDenseEncoder(
        spec, model_dir, threads=threads, max_length=max_length, providers=providers
    )


def build_dense_encoder(
    *,
    model: str,
    backend: Literal["onnx", "torch", "st"],
    device: str,
    models_dir: Path,
    batch_size: int,
    threads: int,
    max_length: int,
    torch_dtype: str = "fp16",
) -> DenseEncoder:
    if backend == "onnx":
        return build_onnx_encoder(
            model, models_dir, device=device, threads=threads, max_length=max_length
        )
    if backend == "torch":
        return TorchDenseEncoder(
            model, device=device, batch_size=batch_size, max_length=max_length, dtype=torch_dtype
        )
    return SentenceTransformersDenseEncoder(
        model, device=device, batch_size=batch_size, max_length=max_length
    )


# --- Indexing orchestration ------------------------------------------------------------------


@dataclass
class IndexStats:
    files_total: int = 0
    files_cached: int = 0
    files_embedded: int = 0
    passages_total: int = 0
    passages_embedded: int = 0
    passages_upserted: int = 0
    embed_seconds: float = 0.0
    upsert_seconds: float = 0.0
    drift: dict[str, float] | None = None


async def upsert_precomputed(
    client: AsyncQdrantClient,
    collection: str,
    passages: Sequence[Passage],
    dense_vectors: np.ndarray,
    sparse: Bm25SparseEncoder,
    *,
    batch: int = 128,
) -> int:
    for start in range(0, len(passages), batch):
        chunk = passages[start : start + batch]
        dense_chunk = dense_vectors[start : start + batch]
        sparse_chunk = await asyncio.to_thread(
            sparse.embed_documents, [p.embed_text for p in chunk]
        )
        points = [
            qm.PointStruct(
                id=point_id(p.passage_id),
                vector={DENSE: d.tolist(), SPARSE: s},
                payload=to_payload(p),
            )
            for p, d, s in zip(chunk, dense_chunk, sparse_chunk, strict=True)
        ]
        async with guard("upsert"):
            await client.upsert(collection, points, wait=True)
    return len(passages)


def render_report(
    stats: IndexStats,
    *,
    model: str,
    backend: str,
    device: str,
    collection: str,
    destination: str,
    skip_nominations: bool,
    total_seconds: float,
) -> str:
    rate = stats.passages_embedded / stats.embed_seconds if stats.embed_seconds > 0 else 0.0
    lines = [
        "# Corpus index report",
        "",
        f"- model: `{model}` (`{backend}` on `{device}`)",
        f"- collection: `{collection}` ({destination})",
        f"- files: {stats.files_total} "
        f"({stats.files_cached} cached, {stats.files_embedded} newly embedded)",
        f"- passages: {stats.passages_total} total, "
        f"{stats.passages_embedded} embedded, {stats.passages_upserted} upserted",
        f"- skip nominations: `{skip_nominations}`",
        f"- embed time: {stats.embed_seconds:.1f}s ({rate:.2f} passages/s)",
        f"- upsert time: {stats.upsert_seconds:.1f}s | total: {total_seconds:.1f}s",
    ]
    if stats.drift:
        d = stats.drift
        lines.append(
            f"- GPU vs CPU-ONNX cosine similarity (n={d['n']}): "
            f"mean={d['mean']:.5f}, p5={d['p5']:.5f}, min={d['min']:.5f}"
        )
    return "\n".join(lines) + "\n"


async def run_index(
    *,
    passages_path: Path,
    cache_root: Path,
    model: str,
    backend: Literal["onnx", "torch", "st"],
    device: str,
    models_dir: Path,
    collection: str,
    qdrant_url: str | None,
    qdrant_path: Path | None,
    recreate: bool,
    embed_only: bool,
    from_cache: bool,
    years: set[int] | None,
    editions: set[str] | None,
    skip_nominations: bool,
    priority_first: bool,
    batch_size: int,
    upsert_batch: int,
    threads: int,
    max_length: int,
    store_dtype: Literal["fp16", "fp32"],
    verify_onnx_drift: int,
    dense_override: DenseEncoder | None = None,
    sparse_override: Bm25SparseEncoder | None = None,
    client_override: AsyncQdrantClient | None = None,
) -> IndexStats:
    files = discover_passage_files(passages_path, years=years, editions=editions)
    if not files:
        raise FileNotFoundError(f"no passage JSONL files found under {passages_path}")

    cache_dir = cache_root / model_slug(model)
    stats = IndexStats(files_total=len(files))
    dense: DenseEncoder | None = dense_override
    sparse: Bm25SparseEncoder | None = sparse_override
    client: AsyncQdrantClient | None = client_override
    owns_client = client_override is None and not embed_only
    collection_ready = False
    drift_samples_passages: list[Passage] = []
    drift_samples_vecs: list[np.ndarray] = []
    t_total = time.perf_counter()

    try:
        if not embed_only:
            if sparse is None:
                sparse = Bm25SparseEncoder(models_dir / "bm25")
            if client is None:
                if qdrant_url:
                    client = AsyncQdrantClient(url=qdrant_url, check_compatibility=False)
                else:
                    target = qdrant_path or (ROOT / "data" / "qdrant")
                    target.mkdir(parents=True, exist_ok=True)
                    client = AsyncQdrantClient(path=str(target))

        for idx, path in enumerate(files, 1):
            passages = filter_and_sort_passages(
                load_passages_file(path),
                years=years,
                editions=editions,
                skip_nominations=skip_nominations,
                priority_first=priority_first,
            )
            if not passages:
                continue
            ids = [p.passage_id for p in passages]
            vecs = load_cached_vectors(cache_dir, path.stem, model=model, passage_ids=ids)
            if vecs is not None:
                stats.files_cached += 1
            else:
                if from_cache:
                    raise FileNotFoundError(
                        f"missing vector cache for {path.stem} in {cache_dir} (--from-cache set)"
                    )
                if dense is None:
                    dense = build_dense_encoder(
                        model=model,
                        backend=backend,
                        device=device,
                        models_dir=models_dir,
                        batch_size=batch_size,
                        threads=threads,
                        max_length=max_length,
                    )
                t0 = time.perf_counter()
                raw = await asyncio.to_thread(
                    dense.embed_documents, [p.embed_text for p in passages]
                )
                stats.embed_seconds += time.perf_counter() - t0
                vecs = np.asarray(raw, dtype=np.float32)
                save_cached_vectors(
                    cache_dir,
                    path.stem,
                    vecs,
                    model=model,
                    backend=backend,
                    passage_ids=ids,
                    store_dtype=store_dtype,
                )
                stats.files_embedded += 1
                stats.passages_embedded += len(passages)

            stats.passages_total += len(passages)
            if verify_onnx_drift > 0 and len(drift_samples_passages) < verify_onnx_drift:
                take = min(verify_onnx_drift - len(drift_samples_passages), len(passages))
                drift_samples_passages.extend(passages[:take])
                drift_samples_vecs.append(vecs[:take])

            if not embed_only and client is not None and sparse is not None:
                if not collection_ready:
                    exists = await client.collection_exists(collection)
                    if recreate or not exists:
                        await create_collection(client, collection, int(vecs.shape[1]))
                    collection_ready = True
                t1 = time.perf_counter()
                stats.passages_upserted += await upsert_precomputed(
                    client, collection, passages, vecs, sparse, batch=upsert_batch
                )
                stats.upsert_seconds += time.perf_counter() - t1

            if idx % 25 == 0 or idx == len(files):
                rate = (
                    stats.passages_embedded / stats.embed_seconds
                    if stats.embed_seconds > 0
                    else 0.0
                )
                print(
                    f"  [{idx}/{len(files)}] passages={stats.passages_total} "
                    f"cached={stats.files_cached} embedded={stats.files_embedded} "
                    f"({rate:.1f} p/s)"
                )

        if verify_onnx_drift > 0 and drift_samples_passages and model in EMBEDDERS:
            onnx_enc = build_onnx_encoder(
                model, models_dir, device="cpu", threads=threads, max_length=max_length
            )
            ref = np.asarray(
                onnx_enc.embed_documents([p.embed_text for p in drift_samples_passages]),
                dtype=np.float32,
            )
            stats.drift = cosine_drift_stats(np.vstack(drift_samples_vecs), ref)

        dest_label = (
            "embed-only (cache)"
            if embed_only
            else (qdrant_url or str(qdrant_path or (ROOT / "data" / "qdrant")))
        )
        report = render_report(
            stats,
            model=model,
            backend=backend,
            device=device,
            collection=collection,
            destination=dest_label,
            skip_nominations=skip_nominations,
            total_seconds=time.perf_counter() - t_total,
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / "index_report.md").write_text(report, encoding="utf-8")
        print(report)
        return stats
    finally:
        if owns_client and client is not None:
            await client.close()


def main(argv: Sequence[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--passages", type=Path, default=ROOT / "data" / "passages")
    ap.add_argument("--vectors-dir", type=Path, default=ROOT / "data" / "vectors")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--model", default=os.environ.get("EMBED_MODEL") or DEFAULT_EMBEDDER)
    ap.add_argument("--backend", choices=("onnx", "torch", "st"), default="onnx")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--upsert-batch", type=int, default=128)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    ap.add_argument("--years", default=None, help="year filter, e.g. 2020-2026 or 2020,2024")
    ap.add_argument("--editions", default=None, help="comma-separated F,A")
    ap.add_argument("--priority-first", action="store_true")
    ap.add_argument("--skip-nominations", action="store_true")
    ap.add_argument("--collection", default="jo_passages")
    ap.add_argument("--qdrant-url", default=None)
    ap.add_argument("--qdrant-path", type=Path, default=None)
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--embed-only", action="store_true", help="only compute & cache .npy vectors")
    ap.add_argument("--from-cache", action="store_true", help="load .npy cache without embedding")
    ap.add_argument(
        "--verify-onnx-drift",
        type=int,
        default=0,
        help="compare N GPU vectors against local CPU ONNX INT8",
    )
    args = ap.parse_args(argv)

    years = set(jo.parse_years(args.years)) if args.years else None
    editions = (
        {e.strip().upper() for e in args.editions.split(",") if e.strip()}
        if args.editions
        else None
    )
    device = resolve_device(args.device)
    asyncio.run(
        run_index(
            passages_path=args.passages,
            cache_root=args.vectors_dir,
            model=args.model,
            backend=args.backend,
            device=device,
            models_dir=args.models_dir,
            collection=args.collection,
            qdrant_url=args.qdrant_url,
            qdrant_path=args.qdrant_path,
            recreate=args.recreate,
            embed_only=args.embed_only,
            from_cache=args.from_cache,
            years=years,
            editions=editions,
            skip_nominations=args.skip_nominations,
            priority_first=args.priority_first,
            batch_size=args.batch_size,
            upsert_batch=args.upsert_batch,
            threads=args.threads,
            max_length=args.max_length,
            store_dtype=args.dtype,
            verify_onnx_drift=args.verify_onnx_drift,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

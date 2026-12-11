"""Repair the spaces inside French amounts in built passages, without a full rebuild.

    uv run python scripts/jo_fix_amounts.py --dry-run
    uv run python scripts/jo_fix_amounts.py --qdrant-url http://localhost:6333

The French layout reader left gaps inside amounts (``641 .711 .000 DA``). ``legal_chunk.clean``
now applies ``join_number_spaces`` to every French line, so new builds are right. This script
brings a corpus built before that fix (the H4 release) up to date in place: for each French
passage file it repairs ``text``, ``embed_text`` and ``text_title``, rewrites the file
atomically, re-embeds only the changed passages, patches their rows in the ``.npy`` cache (the
passage IDs do not change, so the cache stays valid), and upserts just those points to Qdrant
with fresh BM25 vectors. Idempotent: a second run finds nothing to change.

The repair works line by line, as ``clean`` does, so the repaired text is what a rebuild would
store. Part boundaries and ``token_count`` are kept as built.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from qdrant_client import AsyncQdrantClient

from workbench.legal.models import Passage
from workbench.text.normalize import join_number_spaces

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("jo_index", ROOT / "scripts" / "jo_index.py")
assert _spec and _spec.loader
jo_index = importlib.util.module_from_spec(_spec)
sys.modules["jo_index"] = jo_index
_spec.loader.exec_module(jo_index)

FIELDS = ("text", "embed_text", "text_title")


def repair(record: dict) -> bool:
    """Repair one passage record in place; True if anything changed."""
    changed = False
    for field in FIELDS:
        value = record.get(field)
        if isinstance(value, str) and (fixed := join_number_spaces(value)) != value:
            record[field] = fixed
            changed = True
    return changed


def patch_cache(cache_dir: Path, stem: str, passages: list, vectors: np.ndarray) -> bool:
    """Replace the cached rows of ``passages`` by ``vectors``; False if there is no cache.

    The cache keeps the indexer's order (``--priority-first`` sorts it), not the file's, so rows
    are found by passage ID.
    """
    vec_path, meta_path = jo_index.cache_paths(cache_dir, stem)
    if not (vec_path.is_file() and meta_path.is_file()):
        return False
    row = {pid: i for i, pid in enumerate(json.loads(meta_path.read_text())["passage_ids"])}
    if any(p.passage_id not in row for p in passages):
        return False
    cached = np.load(vec_path)
    cached[[row[p.passage_id] for p in passages]] = vectors.astype(cached.dtype)
    tmp = vec_path.with_name(f"{vec_path.stem}.tmp.npy")
    np.save(tmp, cached)
    os.replace(tmp, vec_path)
    return True


def write_atomic(path: Path, records: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


async def run(args: argparse.Namespace) -> int:
    files = sorted(args.passages.glob("F*.jsonl"))
    cache_dir = args.vectors_dir / jo_index.model_slug(args.model)
    dense = sparse = client = None
    totals = {"files": 0, "passages": 0, "embedded": 0, "upserted": 0, "cache_missing": 0}
    started = time.perf_counter()
    for path in files:
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        changed = [i for i, r in enumerate(records) if repair(r)]
        if not changed:
            continue
        totals["files"] += 1
        totals["passages"] += len(changed)
        if args.dry_run:
            continue
        passages = [Passage.model_validate(records[i]) for i in changed]
        if dense is None:
            dense = jo_index.build_onnx_encoder(
                args.model,
                args.models_dir,
                device="cpu",
                threads=args.threads,
                max_length=args.max_length,
            )
        vectors = np.asarray(
            await asyncio.to_thread(dense.embed_documents, [p.embed_text for p in passages]),
            dtype=np.float32,
        )
        totals["embedded"] += len(passages)
        # The passage file is written last: if the run stops before that, the next run finds
        # this file unrepaired and redoes its cache rows and points.
        if not patch_cache(cache_dir, path.stem, passages, vectors):
            totals["cache_missing"] += 1
        if args.qdrant_url:
            if client is None:
                client = AsyncQdrantClient(url=args.qdrant_url, check_compatibility=False)
                sparse = jo_index.Bm25SparseEncoder(args.models_dir / "bm25")
            totals["upserted"] += await jo_index.upsert_precomputed(
                client, args.collection, passages, vectors, sparse
            )
        write_atomic(path, records)
        print(f"{path.stem}: {len(changed)} passage(s) repaired", flush=True)
    if client is not None:
        await client.close()
    mode = "would repair" if args.dry_run else "repaired"
    print(
        f"{mode} {totals['passages']} passage(s) in {totals['files']} file(s); "
        f"{totals['embedded']} re-embedded, {totals['upserted']} upserted, "
        f"{totals['cache_missing']} file(s) without a matching vector cache; "
        f"{time.perf_counter() - started:.0f}s"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--passages", type=Path, default=ROOT / "data" / "passages")
    ap.add_argument("--vectors-dir", type=Path, default=ROOT / "data" / "vectors")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--model", default=os.environ.get("EMBED_MODEL") or jo_index.DEFAULT_EMBEDDER)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--qdrant-url", default=None, help="upsert the repaired points here")
    ap.add_argument("--collection", default="jo_passages")
    ap.add_argument("--dry-run", action="store_true", help="count, change nothing")
    return asyncio.run(run(ap.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())

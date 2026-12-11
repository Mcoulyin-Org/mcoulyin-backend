"""Bring built passages up to date with the current citation names and twin links, in place.

    uv run python scripts/jo_fix_links.py --dry-run
    uv run python scripts/jo_fix_links.py --qdrant-url http://localhost:6333

``legal_chunk.citation_text`` now names "autre" texts from their heading (``Règlement n° 20-01``
/ ``النظام رقم 20-01``, ``Constitution`` / ``الدستور``) and ``jo_build.link_twins`` pairs texts
and pieces the two editions key differently. This script applies both to a corpus built before
(the H4.1 release) without the PDFs: per issue pair it recomputes ``citation_text`` from the
stored metadata and ``twin_id`` from the passage IDs, rewrites the changed files atomically and
sets just those two payload fields in Qdrant. ``embed_text`` is untouched, so no vector changes
and nothing is re-embedded. Idempotent: a second run finds nothing to change.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from workbench.ingest import legal_chunk as lc
from workbench.retrieval.passages import point_id

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("jo_build", ROOT / "scripts" / "jo_build.py")
assert _spec and _spec.loader
jo_build = importlib.util.module_from_spec(_spec)
sys.modules["jo_build"] = jo_build
_spec.loader.exec_module(jo_build)

FIELDS = ("citation_text", "twin_id")


def citation(record: dict) -> str:
    """``citation_text`` as the current chunker writes it, from the stored metadata."""
    text = SimpleNamespace(
        text_type=record["text_type"],
        number=record["text_number"],
        text_date=date.fromisoformat(record["text_date"]) if record["text_date"] else None,
        title=record.get("text_title"),
    )
    return lc.citation_text(text, record["language"])


def refresh(fr: list[dict], ar: list[dict]) -> tuple[list[dict], list[dict]]:
    """Recompute both fields on one issue pair in place; the changed (fr, ar) records."""
    before = {r["passage_id"]: tuple(r[f] for f in FIELDS) for r in fr + ar}
    for r in fr + ar:
        r["citation_text"] = citation(r)
        r["twin_id"] = None
    jo_build.link_twins(fr, ar)

    def changed(records: list[dict]) -> list[dict]:
        return [r for r in records if tuple(r[f] for f in FIELDS) != before[r["passage_id"]]]

    return changed(fr), changed(ar)


def read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_atomic(path: Path, records: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


async def set_payloads(client: AsyncQdrantClient, collection: str, records: list[dict]) -> int:
    """Set both fields on the points that exist; the number of passages not in Qdrant."""
    found = {
        str(p.id)
        for p in await client.retrieve(
            collection, [point_id(r["passage_id"]) for r in records], with_payload=False
        )
    }
    present = [r for r in records if str(point_id(r["passage_id"])) in found]
    ops = [
        qm.SetPayloadOperation(
            set_payload=qm.SetPayload(
                payload={f: r[f] for f in FIELDS}, points=[point_id(r["passage_id"])]
            )
        )
        for r in present
    ]
    for start in range(0, len(ops), 256):
        await client.batch_update_points(collection, ops[start : start + 256], wait=True)
    return len(records) - len(present)


async def run(args: argparse.Namespace) -> int:
    stems = sorted({p.stem[1:] for p in args.passages.glob("[FA]*.jsonl")})
    client = None
    if args.qdrant_url and not args.dry_run:
        client = AsyncQdrantClient(url=args.qdrant_url, check_compatibility=False)
    totals = {"files": 0, "citation_text": 0, "twin_id": 0, "passages": 0, "not_indexed": 0}
    started = time.perf_counter()
    for stem in stems:
        paths = (args.passages / f"F{stem}.jsonl", args.passages / f"A{stem}.jsonl")
        fr, ar = read(paths[0]), read(paths[1])
        before = {r["passage_id"]: dict(r) for r in fr + ar}
        changed_fr, changed_ar = refresh(fr, ar)
        for records, changed, path in ((fr, changed_fr, paths[0]), (ar, changed_ar, paths[1])):
            if not changed:
                continue
            totals["files"] += 1
            totals["passages"] += len(changed)
            for r in changed:
                for f in FIELDS:
                    totals[f] += r[f] != before[r["passage_id"]][f]
            if args.dry_run:
                continue
            # Qdrant first, the file last: a stopped run redoes this file next time.
            if client is not None:
                totals["not_indexed"] += await set_payloads(client, args.collection, changed)
            write_atomic(path, records)
            print(f"{path.stem}: {len(changed)} passage(s) updated", flush=True)
    if client is not None:
        await client.close()
    mode = "would update" if args.dry_run else "updated"
    print(
        f"{mode} {totals['passages']} passage(s) in {totals['files']} file(s): "
        f"{totals['citation_text']} citation_text, {totals['twin_id']} twin_id; "
        f"{totals['not_indexed']} not in Qdrant; "
        f"{time.perf_counter() - started:.0f}s"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--passages", type=Path, default=ROOT / "data" / "passages")
    ap.add_argument("--qdrant-url", default=None, help="set the changed payloads here")
    ap.add_argument("--collection", default="jo_passages")
    ap.add_argument("--dry-run", action="store_true", help="count, change nothing")
    return asyncio.run(run(ap.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())

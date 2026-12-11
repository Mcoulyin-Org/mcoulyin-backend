"""Zero-LLM retrieval evaluation over gazette passages (PRD §6.2–6.3).

Computes Hit@5, Recall@5, Recall@8, MRR@10, MAP@10 and NDCG@10 overall and sliced by language
(FR vs AR) and query tags. Supports either a fast lexical/BM25 baseline (zero model downloads,
usable in CI and smoke tests) or a custom async retriever callable (e.g. Qdrant + bge-m3 + mmarco).

Usage:
    uv run python -m eval.legal.run_retrieval --label baseline \\
        --labels eval/legal/labels_qa.jsonl --passages tests/fixtures/legal/passages.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eval.legal import metrics as m
from eval.legal.schemas import QALabel, load_qa_labels
from eval.metrics import fold
from workbench.legal.models import Passage
from workbench.retrieval.passages import PassageRetriever

REPO = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO / "eval" / "results" / "legal"

Ranker = Callable[[str, int], list[Passage]]


def load_passages(path: Path) -> list[Passage]:
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    out: list[Passage] = []
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(Passage.model_validate_json(line))
    return out


class LexicalBM25Ranker:
    """Pure-Python Okapi BM25 over folded ``embed_text`` (fast baseline, zero model deps)."""

    def __init__(self, passages: Sequence[Passage], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.passages = list(passages)
        self.k1, self.b = k1, b
        self._docs = [fold(p.embed_text).split() for p in self.passages]
        self._tfs = [Counter(tokens) for tokens in self._docs]
        self._avgdl = sum(len(d) for d in self._docs) / len(self._docs) if self._docs else 1.0
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(self._docs)
        self._idf = {term: math.log(1.0 + (n - c + 0.5) / (c + 0.5)) for term, c in df.items()}

    def __call__(self, query: str, top_k: int = 10) -> list[Passage]:
        terms = fold(query).split()
        scored: list[tuple[float, int]] = []
        for idx, tf in enumerate(self._tfs):
            dl = len(self._docs[idx])
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0:
                scored.append((score, idx))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [self.passages[idx] for _, idx in scored[:top_k]]


def evaluate_retrieval(
    labels: Sequence[QALabel],
    ranker: Ranker,
    *,
    depth: int = 10,
    only_split: str = "all",
) -> dict[str, Any]:
    """Run ``ranker`` on every answerable QA label and compute IR metrics."""
    rows: list[dict[str, Any]] = []
    for label in labels:
        if label.expect != "answer" or not label.gold_articles:
            continue
        if only_split != "all" and label.split != only_split:
            continue
        hits = ranker(label.question, depth)
        ranked_keys = m.dedup_ranked(m.match_key(p.text_key, p.article) for p in hits)
        relevant = {m.match_key(g.text_key, g.article) for g in label.gold_articles}
        grades = {m.match_key(g.text_key, g.article): g.grade for g in label.gold_articles}
        rows.append(
            {
                "id": label.id,
                "lang": label.lang,
                "slices": list(label.slices),
                "hit@5": m.hit_at_k(ranked_keys, relevant, 5),
                "recall@5": m.recall_at_k(ranked_keys, relevant, 5),
                "recall@8": m.recall_at_k(ranked_keys, relevant, 8),
                "mrr@10": m.mrr_at_k(ranked_keys, relevant, 10),
                "map@10": m.ap_at_k(ranked_keys, relevant, 10),
                "ndcg@10": m.ndcg_at_k(ranked_keys, grades, 10),
                "top_ids": [p.passage_id for p in hits[:5]],
            }
        )

    def _agg(subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(subset),
            "hit@5": m.mean(r["hit@5"] for r in subset),
            "recall@5": m.mean(r["recall@5"] for r in subset),
            "recall@8": m.mean(r["recall@8"] for r in subset),
            "mrr@10": m.mean(r["mrr@10"] for r in subset),
            "map@10": m.mean(r["map@10"] for r in subset),
            "ndcg@10": m.mean(r["ndcg@10"] for r in subset),
        }

    by_lang = {lang: _agg([r for r in rows if r["lang"] == lang]) for lang in ("fr", "ar")}
    slice_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        for sl in r["slices"]:
            slice_map[sl].append(r)
    by_slice = {sl: _agg(items) for sl, items in sorted(slice_map.items())}
    overall = _agg(rows)
    overall["hit@5_parity_gap"] = m.parity_gap(by_lang["fr"]["hit@5"], by_lang["ar"]["hit@5"])
    overall["mrr@10_parity_gap"] = m.parity_gap(by_lang["fr"]["mrr@10"], by_lang["ar"]["mrr@10"])

    return {"overall": overall, "by_lang": by_lang, "by_slice": by_slice, "rows": rows}


async def evaluate_passage_retriever(
    labels: Sequence[QALabel],
    retriever: PassageRetriever,
    *,
    depth: int = 10,
    only_split: str = "all",
) -> dict[str, Any]:
    """Evaluate P2's ``PassageRetriever`` before (fused) and after cross-encoder reranking."""
    rows: list[dict[str, Any]] = []
    for label in labels:
        if label.expect != "answer" or not label.gold_articles:
            continue
        if only_split != "all" and label.split != only_split:
            continue
        t0 = time.perf_counter()
        fused_hits = await retriever.search(label.question, limit=max(depth, 30))
        ms_search = round((time.perf_counter() - t0) * 1000, 1)
        t1 = time.perf_counter()
        reranked_hits = await retriever.rerank(label.question, fused_hits, top_n=depth)
        ms_rerank = round((time.perf_counter() - t1) * 1000, 1)

        fused_keys = m.dedup_ranked(
            m.match_key(h.passage.text_key, h.passage.article) for h in fused_hits
        )[:depth]
        reranked_keys = m.dedup_ranked(
            m.match_key(h.passage.text_key, h.passage.article) for h in reranked_hits
        )
        relevant = {m.match_key(g.text_key, g.article) for g in label.gold_articles}
        grades = {m.match_key(g.text_key, g.article): g.grade for g in label.gold_articles}
        rows.append(
            {
                "id": label.id,
                "lang": label.lang,
                "slices": list(label.slices),
                "hit@5_fused": m.hit_at_k(fused_keys, relevant, 5),
                "mrr@10_fused": m.mrr_at_k(fused_keys, relevant, 10),
                "hit@5": m.hit_at_k(reranked_keys, relevant, 5),
                "recall@5": m.recall_at_k(reranked_keys, relevant, 5),
                "recall@8": m.recall_at_k(reranked_keys, relevant, 8),
                "mrr@10": m.mrr_at_k(reranked_keys, relevant, 10),
                "map@10": m.ap_at_k(reranked_keys, relevant, 10),
                "ndcg@10": m.ndcg_at_k(reranked_keys, grades, 10),
                "ms_search": ms_search,
                "ms_rerank": ms_rerank,
                "top_ids": [h.passage.passage_id for h in reranked_hits[:5]],
            }
        )

    def _agg(subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n": len(subset),
            "hit@5_fused": m.mean(r["hit@5_fused"] for r in subset),
            "mrr@10_fused": m.mean(r["mrr@10_fused"] for r in subset),
            "hit@5": m.mean(r["hit@5"] for r in subset),
            "recall@5": m.mean(r["recall@5"] for r in subset),
            "recall@8": m.mean(r["recall@8"] for r in subset),
            "mrr@10": m.mean(r["mrr@10"] for r in subset),
            "map@10": m.mean(r["map@10"] for r in subset),
            "ndcg@10": m.mean(r["ndcg@10"] for r in subset),
        }

    by_lang = {lang: _agg([r for r in rows if r["lang"] == lang]) for lang in ("fr", "ar")}
    slice_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        for sl in r["slices"]:
            slice_map[sl].append(r)
    by_slice = {sl: _agg(items) for sl, items in sorted(slice_map.items())}
    overall = _agg(rows)
    overall["hit@5_parity_gap"] = m.parity_gap(by_lang["fr"]["hit@5"], by_lang["ar"]["hit@5"])
    overall["mrr@10_parity_gap"] = m.parity_gap(by_lang["fr"]["mrr@10"], by_lang["ar"]["mrr@10"])
    return {"overall": overall, "by_lang": by_lang, "by_slice": by_slice, "rows": rows}


def render_retrieval_markdown(result: dict[str, Any], label: str) -> str:
    ov = result["overall"]
    lines = [
        f"# Legal Retrieval Eval — {label}",
        "",
        "| Group | n | Hit@5 | Recall@5 | Recall@8 | MRR@10 | MAP@10 | NDCG@10 |",
        "|---|---|---|---|---|---|---|---|",
        f"| **overall** | {ov['n']} | {ov['hit@5']} | {ov['recall@5']} | {ov['recall@8']} "
        f"| {ov['mrr@10']} | {ov['map@10']} | {ov['ndcg@10']} |",
    ]
    for lang, g in result["by_lang"].items():
        lines.append(
            f"| {lang} | {g['n']} | {g['hit@5']} | {g['recall@5']} | {g['recall@8']} "
            f"| {g['mrr@10']} | {g['map@10']} | {g['ndcg@10']} |"
        )
    for sl, g in result["by_slice"].items():
        lines.append(
            f"| slice:{sl} | {g['n']} | {g['hit@5']} | {g['recall@5']} | {g['recall@8']} "
            f"| {g['mrr@10']} | {g['map@10']} | {g['ndcg@10']} |"
        )
    lines += [
        "",
        f"- FR–AR Hit@5 parity gap: `{ov['hit@5_parity_gap']}`",
        f"- FR–AR MRR@10 parity gap: `{ov['mrr@10_parity_gap']}`",
    ]
    return "\n".join(lines) + "\n"


async def _run_qdrant_eval(
    labels: Sequence[QALabel],
    *,
    passages_path: Path,
    qdrant_url: str | None,
    qdrant_path: Path | None,
    collection: str,
    only_split: str,
) -> dict[str, Any]:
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
    if qdrant_path is not None:
        client = AsyncQdrantClient(path=str(qdrant_path))
    elif qdrant_url:
        client = AsyncQdrantClient(url=qdrant_url, check_compatibility=False)
    else:
        client = AsyncQdrantClient(location=":memory:")
    try:
        if qdrant_path is None and not qdrant_url:
            passages = load_passages(passages_path)
            await create_collection(client, collection, dense.dim)
            await upsert_passages(client, collection, passages, dense, sparse)
        retriever = PassageRetriever(
            client,
            collection,
            dense=dense,
            sparse=sparse,
            reranker=reranker,
            settings=ret.model_copy(update={"qdrant_collection": collection}),
        )
        return await evaluate_passage_retriever(labels, retriever, only_split=only_split)
    finally:
        await client.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run zero-LLM retrieval eval on legal passages.")
    parser.add_argument("--label", required=True, help="Label for eval/results/legal output")
    parser.add_argument("--labels", type=Path, default=Path("eval/legal/labels_qa.jsonl"))
    parser.add_argument("--passages", type=Path, default=Path("data/passages"))
    parser.add_argument("--backend", choices=("lexical", "qdrant"), default="lexical")
    parser.add_argument("--qdrant-url", default=None, help="Live Qdrant URL (omit for :memory:)")
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=None,
        help="Local on-disk Qdrant directory (matches scripts/jo_index.py --qdrant-path)",
    )
    parser.add_argument("--collection", default="jo_passages", help="Qdrant passage collection")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)
    if args.qdrant_url and args.qdrant_path is not None:
        print("ERROR: pass at most one of --qdrant-url or --qdrant-path", file=sys.stderr)
        return 2

    labels = load_qa_labels(args.labels)
    if args.backend == "qdrant":
        result = asyncio.run(
            _run_qdrant_eval(
                labels,
                passages_path=args.passages,
                qdrant_url=args.qdrant_url,
                qdrant_path=args.qdrant_path,
                collection=args.collection,
                only_split=args.split,
            )
        )
    else:
        passages = load_passages(args.passages)
        result = evaluate_retrieval(labels, LexicalBM25Ranker(passages), only_split=args.split)
    md = render_retrieval_markdown(result, args.label)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stem = args.out_dir / f"{stamp}-retrieval-{args.label}"
    stem.with_suffix(".json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())

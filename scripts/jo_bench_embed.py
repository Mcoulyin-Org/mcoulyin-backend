"""Benchmark multilingual embedder candidates on gazette passages (CPU or G4 GPU).

    uv run python scripts/jo_bench_embed.py \\
        --passages data/fixtures/passages_20.jsonl \\
        --models BAAI/bge-m3 microsoft/harrier-oss-v1-0.6b google/embeddinggemma-300m \\
        --backend torch --device cuda --batch-size 64 \\
        --out data/bench_embed.md

Compares dense-only, BM25-only, hybrid RRF, and bilingual FR+AR multi-arm RRF (plus optional
cross-encoder reranking) across:
1. A 60-query Algerian legal suite (12 topics from ``passages_20.jsonl`` x 5 languages:
   FR, AR, EN, Darija, Arabizi).
2. Optional ``--labels eval/legal/labels_qa.jsonl`` (scores every answerable label whose gold
   ``text_key`` is present in the passage pool).

Reuses the ``.npy`` vector cache from ``scripts/jo_index.py`` so repeated RRF/reranker runs do
not re-embed passages.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from workbench.legal.models import Passage
from workbench.retrieval.embed import Bm25SparseEncoder
from workbench.retrieval.registry import EMBEDDERS, RERANKERS
from workbench.retrieval.rerank import OnnxReranker
from workbench.retrieval.rerank import passage as rerank_text

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("jo_index", ROOT / "scripts" / "jo_index.py")
ji = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ji
_spec.loader.exec_module(ji)

FULL_CORPUS_ESTIMATE = 179_000

# 12 real Algerian legal rules from data/fixtures/passages_20.jsonl (2020-2026),
# queried in FR, AR, EN, Algerian Darija (Arabic script), and Algerian Arabizi (Latin script).
# Gold target is (text_key, article) — matches either French or Arabic twin.
MULTILINGUAL_SUITE: list[dict[str, Any]] = [
    {
        "id": "t01_mourabaha",
        "gold": ("autre-25-09", "8"),
        "queries": {
            "fr": (
                "À quel moment les stocks sont-ils considérés comme vendus "
                "dans un contrat de Mourabaha ?"
            ),
            "ar": "متى تعتبر المخزونات مباعة في إطار عقد المرابحة؟",
            "en": "When are inventories considered sold under a Murabaha Islamic banking contract?",
            "darija": "وقتاش يتحسبو السلع مباعة في عقد المرابحة في البنوك؟",
            "arabizi": "wa9tach yet7asbo l'marchandise mbi3a f contrat mourabaha ta3 l'banque?",
        },
    },
    {
        "id": "t02_boal_deadline",
        "gold": ("autre-25-08", "8"),
        "queries": {
            "fr": (
                "Quel est le délai de publication des états financiers des banques "
                "au BOAL après la fin de l'exercice ?"
            ),
            "ar": (
                "ما هو أجل نشر الكشوف المالية للبنوك والمؤسسات المالية "
                "في النشرة الرسمية للإعلانات القانونية؟"
            ),
            "en": (
                "What is the deadline for financial institutions to publish "
                "their financial statements in the BOAL?"
            ),
            "darija": "شحال عندهم البنوك وقت باش ينشرو الكشوف المالية تاعهم بعد نهاية السنة؟",
            "arabizi": "ch7al 3andhom l'banques wa9t bach ynechrou les bilans ta3hom f BOAL?",
        },
    },
    {
        "id": "t03_bank_compliance_24m",
        "gold": ("autre-25-08", "9"),
        "queries": {
            "fr": (
                "De quel délai disposent les établissements bancaires en activité "
                "pour se conformer au règlement comptable 25-08 ?"
            ),
            "ar": "ما هي المهلة الممنوحة للمؤسسات المالية الممارسة للتطابق مع أحكام النظام 25-08؟",
            "en": (
                "How many months do active banks have to comply with "
                "Bank of Algeria accounting regulation 25-08?"
            ),
            "darija": "شحال عطاوهم مهلة للبنوك باش يطبقو النظام الجديد تاع المحاسبة 25-08؟",
            "arabizi": "ch7al l'délai li 3tawh l'les banques bach ytba9o règlement 25-08?",
        },
    },
    {
        "id": "t04_aerodrome_cert",
        "gold": ("dex-26-107", "5"),
        "queries": {
            "fr": (
                "En combien d'exemplaires la demande de certification d'un aérodrome "
                "international doit-elle être déposée à l'agence de l'aviation civile ?"
            ),
            "ar": (
                "بكم نسخة يودع طلب شهادة المطار ذي الاستعمال الدولي "
                "لدى الوكالة الوطنية للطيران المدني؟"
            ),
            "en": (
                "How many copies are required to apply for international aerodrome "
                "certification from the civil aviation agency?"
            ),
            "darija": "بشحال من نسخة يدفعو طلب شهادة المطار الدولي عند وكالة الطيران المدني؟",
            "arabizi": "b ch7al men copie ydef3o talab ta3 certification aéroport international?",
        },
    },
    {
        "id": "t05_cancer_commission",
        "gold": ("dp-24-65", "5"),
        "queries": {
            "fr": (
                "À quelle fréquence se réunit la Commission nationale de prévention "
                "et de lutte contre le cancer en session ordinaire ?"
            ),
            "ar": "كم مرة تجتمع اللجنة الوطنية للوقاية من مرض السرطان ومكافحته في دورة عادية؟",
            "en": (
                "How often does the National Commission for Cancer Prevention "
                "and Control meet in ordinary session?"
            ),
            "darija": "كل شحال تجتمع اللجنة الوطنية تاع مكافحة السرطان؟",
            "arabizi": "kol ch7al tejtama3 la commission nationale contre le cancer?",
        },
    },
    {
        "id": "t06_waste_collector",
        "gold": ("dex-24-61", "3"),
        "queries": {
            "fr": (
                "Quelle autorisation doit détenir une personne physique pour exercer "
                "l'activité de collecte de papier usagé et déchets ?"
            ),
            "ar": (
                "ما هي الرخصة التي يجب أن يحوزها الشخص الطبيعي لممارسة نشاط "
                "جمع الورق المستعمل والنفايات؟"
            ),
            "en": (
                "What permit must an individual hold to operate as a collector "
                "of used paper and recyclable waste?"
            ),
            "darija": "واش لازم رخصة باش واحد يخدم في جمع الكارطون والورق والنفايات؟",
            "arabizi": "wach lazem rokhsa bach wa7ed yekhdem f collecte ta3 l'papier w dechets?",
        },
    },
    {
        "id": "t07_tipaza_fishermen",
        "gold": ("arri-20230907-1", "4"),
        "queries": {
            "fr": (
                "Quelles conditions doivent remplir les pêcheurs pour bénéficier "
                "de l'indemnisation de leurs embarcations endommagées ?"
            ),
            "ar": (
                "ما هي الشروط التي يجب أن تتوفر في الصيادين للاستفادة "
                "من التعويض عن قوارب وسفن الصيد؟"
            ),
            "en": (
                "What eligibility conditions must fishermen meet to receive "
                "compensation for damaged fishing boats?"
            ),
            "darija": "واش هي الشروط باش الصيادين يستفادو من التعويض على الفلوكات تاعهم؟",
            "arabizi": (
                "wach homa les conditions bach les pêcheurs yeddiw ta3wid 3la flouka ta3hom?"
            ),
        },
    },
    {
        "id": "t08_veterinary_mandate",
        "gold": ("dex-20-341", "8"),
        "queries": {
            "fr": (
                "Quelle est la durée du mandat des membres du comité national "
                "désignés par l'autorité vétérinaire ?"
            ),
            "ar": "ما هي مدة عهدة أعضاء اللجنة الوطنية المعينين بقرار من السلطة البيطرية الوطنية؟",
            "en": (
                "How long is the term of office for members of the national "
                "committee appointed by the veterinary authority?"
            ),
            "darija": "شحال تشد عهدة أعضاء اللجنة الوطنية البيطرية؟",
            "arabizi": "ch7al l'mandat ta3 a3da2 lajnat l'baytara l'wataniya?",
        },
    },
    {
        "id": "t09_agri_consulting_rc",
        "gold": ("dex-21-217", "2"),
        "queries": {
            "fr": (
                "Les activités d'études et de conseils en agriculture et forêts "
                "sont-elles soumises au registre du commerce ?"
            ),
            "ar": "هل تخضع أنشطة الدراسات والاستشارات في ميادين الفلاحة والغابات للسجل التجاري؟",
            "en": (
                "Are agricultural, rural development, and forestry consulting "
                "activities required to register in the commercial register?"
            ),
            "darija": "ياخي مكاتب الدراسات والاستشارات الفلاحية لازم يديرو سجل تجاري؟",
            "arabizi": (
                "yakhi bureaux d'etudes f l'agriculture lazem 3andhom registre de commerce?"
            ),
        },
    },
    {
        "id": "t10_adhoc_7days",
        "gold": ("dex-21-216", "7"),
        "queries": {
            "fr": (
                "Dans quel délai le comité ad hoc doit-il se réunir "
                "après réception de la demande en cas de litige ?"
            ),
            "ar": "في أي أجل تجتمع اللجنة الخاصة بعد استلام طلب المعني عند وجود نزاع؟",
            "en": (
                "Within how many days must the ad hoc dispute committee "
                "convene after receiving a request?"
            ),
            "darija": "في شحال من نهار لازم تجتمع اللجنة الخاصة كي يوصلها طلب تاع نزاع؟",
            "arabizi": (
                "f ch7al men nhar lazem tejtama3 lajnat l'khassa ki yousalha talab ta3 niza3?"
            ),
        },
    },
    {
        "id": "t11_grated_cheese",
        "gold": ("arri-20220330-1", "6"),
        "queries": {
            "fr": (
                "Quelle est la limite maximale d'additif anti-mottant "
                "autorisée dans le fromage râpé ?"
            ),
            "ar": "ما هو الحد الأقصى المسموح به لإضافة المواد المضادة للتكتل في الجبن المبشور؟",
            "en": (
                "What is the maximum allowed limit of anti-caking agent added to grated cheese?"
            ),
            "darija": "شحال الحد المسموح بيه تاع المادة لي تمنع التكتل في الفرماج المرحي؟",
            "arabizi": "ch7al l'max li masmou7 bih ta3 anti-mottant f fromage râpé?",
        },
    },
    {
        "id": "t12_referendum_ballot",
        "gold": ("dp-20-251", "2"),
        "queries": {
            "fr": (
                "Combien de bulletins de vote sont mis à la disposition de chaque "
                "électeur pour le référendum sur la révision de la Constitution ?"
            ),
            "ar": "كم ورقة تصويت توضع تحت تصرف كل ناخب في استفتاء مشروع تعديل الدستور؟",
            "en": (
                "How many ballot papers are provided to each voter for the "
                "constitutional revision referendum?"
            ),
            "darija": "شحال من ورقة تصويت يعطيو لكل ناخب في استفتاء الدستور؟",
            "arabizi": "ch7al men war9a ta3 vote ya3tiw l kol nakheb f istifta2 dostour?",
        },
    },
]

LANGUAGES = ("fr", "ar", "en", "darija", "arabizi")


class InMemoryBM25:
    """Fast in-memory IDF-weighted sparse ranker matching Qdrant's BM25 modifier."""

    def __init__(self, passages: Sequence[Passage], encoder: Bm25SparseEncoder) -> None:
        self._encoder = encoder
        vecs = encoder.embed_documents([p.embed_text for p in passages])
        df: Counter[int] = Counter()
        self._postings: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for doc_idx, v in enumerate(vecs):
            for tok, val in zip(v.indices, v.values, strict=True):
                df[tok] += 1
                self._postings[tok].append((doc_idx, val))
        n = len(passages)
        self._idf = {
            tok: math.log((n - count + 0.5) / (count + 0.5) + 1.0) for tok, count in df.items()
        }

    def rank(self, query: str, *, limit: int = 50) -> list[int]:
        qv = self._encoder.embed_query(query)
        scores: dict[int, float] = defaultdict(float)
        for tok, qval in zip(qv.indices, qv.values, strict=True):
            idf = self._idf.get(tok, 0.0)
            if idf <= 0.0:
                continue
            w = qval * idf
            for doc_idx, dval in self._postings.get(tok, ()):
                scores[doc_idx] += dval * w
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return [idx for idx, _ in ranked[:limit]]


def rrf_fuse(rankings: Sequence[Sequence[int]], *, k: int = 2, limit: int = 40) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for rank_list in rankings:
        for rank, idx in enumerate(rank_list[:limit]):
            scores[idx] += 1.0 / (k + rank + 1)
    return [idx for idx, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def dense_rank(
    qvec: np.ndarray,
    doc_matrix: np.ndarray,
    *,
    mask: np.ndarray | None = None,
    limit: int = 40,
) -> list[int]:
    sims = doc_matrix @ qvec
    if mask is not None:
        sims = np.where(mask, sims, -1e9)
    k = min(limit, sims.shape[0])
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    return top.tolist()


def score_hits(
    ranked_indices: Sequence[int],
    passages: Sequence[Passage],
    relevant: set[tuple[str, str | None]],
) -> tuple[int, int, float]:
    for rank, idx in enumerate(ranked_indices[:10], 1):
        p = passages[idx]
        if (p.text_key, p.article) in relevant:
            return (1 if rank == 1 else 0), (1 if rank <= 5 else 0), 1.0 / rank
    return 0, 0, 0.0


def load_qa_suite(labels_path: Path, passages: Sequence[Passage]) -> list[dict[str, Any]]:
    present_keys = {p.text_key for p in passages}
    items: list[dict[str, Any]] = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("expect") != "answer" or not row.get("gold_articles"):
            continue
        gold = {(g["text_key"], g.get("article")) for g in row["gold_articles"]}
        if not any(tk in present_keys for tk, _ in gold):
            continue
        items.append(
            {
                "id": row["id"],
                "lang": row["lang"],
                "question": row["question"],
                "gold": gold,
            }
        )
    return items


def peak_cuda_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    except ImportError:
        pass
    return None


def reset_cuda_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
    except ImportError:
        pass


def load_or_embed_pool(
    passages: Sequence[Passage],
    *,
    cache_root: Path,
    pool_stem: str,
    model: str,
    backend: str,
    encoder,
    store_dtype: str = "fp16",
) -> tuple[np.ndarray, float, bool]:
    cache_dir = cache_root / ji.model_slug(model)
    ids = [p.passage_id for p in passages]
    cached = ji.load_cached_vectors(cache_dir, pool_stem, model=model, passage_ids=ids)
    if cached is not None:
        return cached, 0.0, True
    t0 = time.perf_counter()
    vecs = np.asarray(
        encoder.embed_documents([p.embed_text for p in passages]),
        dtype=np.float32,
    )
    dt = time.perf_counter() - t0
    ji.save_cached_vectors(
        cache_dir,
        pool_stem,
        vecs,
        model=model,
        backend=backend,
        passage_ids=ids,
        store_dtype=store_dtype,
    )
    return vecs, dt, False


def _rerank_candidates(
    reranker: OnnxReranker, query: str, indices: Sequence[int], passages: Sequence[Passage]
) -> list[int]:
    cand = list(indices[:20])
    if not cand:
        return []
    texts = [
        rerank_text(
            passages[i].citation_text,
            (*passages[i].section_path, passages[i].article_label),
            passages[i].text,
        )
        for i in cand
    ]
    scores = reranker.score(query, texts)
    paired = sorted(zip(cand, scores, strict=True), key=lambda x: -x[1])
    return [i for i, _ in paired]


def benchmark_model(
    model: str,
    passages: Sequence[Passage],
    bm25: InMemoryBM25,
    *,
    qa_items: Sequence[dict[str, Any]],
    cache_root: Path,
    pool_stem: str,
    backend: str,
    device: str,
    models_dir: Path,
    batch_size: int,
    threads: int,
    max_length: int,
    rrf_k: int,
    reranker: OnnxReranker | None,
    verify_onnx_drift: int,
) -> dict[str, Any]:
    reset_cuda_peak()
    t_load = time.perf_counter()
    encoder = ji.build_dense_encoder(
        model=model,
        backend=backend,
        device=device,
        models_dir=models_dir,
        batch_size=batch_size,
        threads=threads,
        max_length=max_length,
    )
    load_s = time.perf_counter() - t_load

    doc_vecs, embed_s, from_cache = load_or_embed_pool(
        passages,
        cache_root=cache_root,
        pool_stem=pool_stem,
        model=model,
        backend=backend,
        encoder=encoder,
    )
    # Normalize defensively in case of fp16 rounding.
    norms = np.maximum(np.linalg.norm(doc_vecs, axis=1, keepdims=True), 1e-12)
    doc_vecs = doc_vecs / norms

    fr_mask = np.asarray([p.language == "fr" for p in passages], dtype=bool)
    ar_mask = np.asarray([p.language == "ar" for p in passages], dtype=bool)

    # Measure query latency & score the 60-query 5-language suite (only topics present in pool).
    present_keys = {p.text_key for p in passages}
    active_topics = [t for t in MULTILINGUAL_SUITE if t["gold"][0] in present_keys]

    q_times: list[float] = []
    qvecs: dict[tuple[str, str], np.ndarray] = {}
    for topic in active_topics:
        for lang in LANGUAGES:
            t0 = time.perf_counter()
            qv = np.asarray(encoder.embed_query(topic["queries"][lang]), dtype=np.float32)
            q_times.append(time.perf_counter() - t0)
            qvecs[(topic["id"], lang)] = qv / max(float(np.linalg.norm(qv)), 1e-12)

    modes = ["bm25_raw", "dense_raw", "hybrid_raw", "hybrid_rewrite"]
    if reranker is not None:
        modes.append("hybrid_rewrite_rerank")
    multi_scores: dict[str, dict[str, list[tuple[int, int, float]]]] = {
        m: defaultdict(list) for m in modes
    }

    for topic in active_topics:
        relevant = {topic["gold"]}
        q_fr_vec = qvecs[(topic["id"], "fr")]
        q_ar_vec = qvecs[(topic["id"], "ar")]
        r_fr_lang = dense_rank(q_fr_vec, doc_vecs, mask=fr_mask)
        r_ar_lang = dense_rank(q_ar_vec, doc_vecs, mask=ar_mask)
        for lang in LANGUAGES:
            q_text = topic["queries"][lang]
            r_bm25 = bm25.rank(q_text)
            r_dense = dense_rank(qvecs[(topic["id"], lang)], doc_vecs)
            r_hybrid = rrf_fuse([r_dense, r_bm25], k=rrf_k)
            r_bm25_bi = bm25.rank(f"{q_text}\n{topic['queries']['fr']}\n{topic['queries']['ar']}")
            r_rewrite = rrf_fuse([r_dense, r_bm25_bi, r_fr_lang, r_ar_lang], k=rrf_k)

            multi_scores["bm25_raw"][lang].append(score_hits(r_bm25, passages, relevant))
            multi_scores["dense_raw"][lang].append(score_hits(r_dense, passages, relevant))
            multi_scores["hybrid_raw"][lang].append(score_hits(r_hybrid, passages, relevant))
            multi_scores["hybrid_rewrite"][lang].append(score_hits(r_rewrite, passages, relevant))
            if reranker is not None:
                rerank_q = (
                    topic["queries"]["ar"] if lang in ("ar", "darija") else topic["queries"]["fr"]
                )
                r_rr = _rerank_candidates(reranker, rerank_q, r_rewrite, passages)
                multi_scores["hybrid_rewrite_rerank"][lang].append(
                    score_hits(r_rr, passages, relevant)
                )

    def _agg(rows: Sequence[tuple[int, int, float]]) -> dict[str, float]:
        n = max(1, len(rows))
        return {
            "n": len(rows),
            "hit@1": round(sum(r[0] for r in rows) / n, 4),
            "hit@5": round(sum(r[1] for r in rows) / n, 4),
            "mrr@10": round(sum(r[2] for r in rows) / n, 4),
        }

    multi_summary: dict[str, dict[str, Any]] = {}
    for mode in modes:
        by_lang = {lang: _agg(multi_scores[mode][lang]) for lang in LANGUAGES}
        all_rows = [r for lang in LANGUAGES for r in multi_scores[mode][lang]]
        multi_summary[mode] = {"overall": _agg(all_rows), "by_lang": by_lang}

    # Optional official eval/legal/labels_qa.jsonl scoring.
    qa_summary: dict[str, Any] | None = None
    if qa_items:
        qa_rows: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
        qa_by_lang: dict[str, dict[str, list[tuple[int, int, float]]]] = {
            m: defaultdict(list) for m in ("bm25", "dense", "hybrid", "hybrid_rerank")
        }
        for item in qa_items:
            qv = np.asarray(encoder.embed_query(item["question"]), dtype=np.float32)
            qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
            r_b = bm25.rank(item["question"])
            r_d = dense_rank(qv, doc_vecs)
            r_h = rrf_fuse([r_d, r_b], k=rrf_k)
            for name, ranking in (("bm25", r_b), ("dense", r_d), ("hybrid", r_h)):
                sc = score_hits(ranking, passages, item["gold"])
                qa_rows[name].append(sc)
                qa_by_lang[name][item["lang"]].append(sc)
            if reranker is not None:
                r_rr = _rerank_candidates(reranker, item["question"], r_h, passages)
                sc = score_hits(r_rr, passages, item["gold"])
                qa_rows["hybrid_rerank"].append(sc)
                qa_by_lang["hybrid_rerank"][item["lang"]].append(sc)
        qa_summary = {
            name: {
                "overall": _agg(rows),
                "by_lang": {lg: _agg(qa_by_lang[name][lg]) for lg in sorted(qa_by_lang[name])},
            }
            for name, rows in qa_rows.items()
        }

    drift = None
    if verify_onnx_drift > 0 and backend != "onnx" and model in EMBEDDERS:
        sample = passages[: min(verify_onnx_drift, len(passages))]
        onnx_enc = ji.build_onnx_encoder(
            model, models_dir, device="cpu", threads=threads, max_length=max_length
        )
        ref = np.asarray(onnx_enc.embed_documents([p.embed_text for p in sample]), dtype=np.float32)
        drift = ji.cosine_drift_stats(doc_vecs[: len(sample)], ref)

    rate = len(passages) / embed_s if embed_s > 0 else None
    return {
        "model": model,
        "backend": backend,
        "device": device,
        "dim": int(doc_vecs.shape[1]),
        "pool_size": len(passages),
        "load_s": round(load_s, 2),
        "from_cache": from_cache,
        "embed_s": round(embed_s, 2),
        "passages_per_s": round(rate, 2) if rate else None,
        "est_179k_min": round(FULL_CORPUS_ESTIMATE / rate / 60, 1) if rate else None,
        "query_ms": round(sum(q_times) / max(1, len(q_times)) * 1000, 1),
        "peak_vram_mb": peak_cuda_mb(),
        "onnx_drift": drift,
        "multilingual": multi_summary,
        "qa": qa_summary,
    }


def render_markdown(results: Sequence[dict[str, Any]], *, pool_size: int, rrf_k: int) -> str:
    lines = [
        "# Embedder Benchmark Report",
        "",
        f"Pool: **{pool_size}** passages | RRF `k={rrf_k}`.",
        "",
        "## Speed & Footprint",
        "",
        "| Model | Backend | Dim | Passages/s | Est. 179k (min) "
        "| Query ms | Peak VRAM (MB) | ONNX drift (mean/min) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        pps = f"{r['passages_per_s']:.1f}" if r["passages_per_s"] else "cached"
        est = f"{r['est_179k_min']:.1f}" if r["est_179k_min"] else "cached"
        vram = f"{r['peak_vram_mb']:.0f}" if r["peak_vram_mb"] is not None else "n/a"
        drift = (
            f"{r['onnx_drift']['mean']:.4f} / {r['onnx_drift']['min']:.4f}"
            if r["onnx_drift"]
            else "n/a"
        )
        lines.append(
            f"| `{r['model']}` | {r['backend']} ({r['device']}) | {r['dim']} | {pps} | {est} "
            f"| {r['query_ms']:.1f} | {vram} | {drift} |"
        )

    lines += [
        "",
        "## 60-Query Multilingual Suite (12 JO Topics x FR / AR / EN / Darija / Arabizi)",
        "",
        "| Model | Mode | Hit@1 | Hit@5 | MRR@10 | FR H@5 | AR H@5 "
        "| EN H@5 | Darija H@5 | Arabizi H@5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        for mode, data in r["multilingual"].items():
            ov = data["overall"]
            bl = data["by_lang"]
            lines.append(
                f"| `{r['model']}` | {mode} | {ov['hit@1']:.1%} | {ov['hit@5']:.1%} "
                f"| {ov['mrr@10']:.3f} | {bl['fr']['hit@5']:.1%} | {bl['ar']['hit@5']:.1%} "
                f"| {bl['en']['hit@5']:.1%} | {bl['darija']['hit@5']:.1%} "
                f"| {bl['arabizi']['hit@5']:.1%} |"
            )

    if any(r.get("qa") for r in results):
        lines += [
            "",
            "## Official QA Labels (`eval/legal/labels_qa.jsonl`)",
            "",
            "| Model | Mode | n | Hit@1 | Hit@5 | MRR@10 | FR H@5 | AR H@5 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in results:
            if not r.get("qa"):
                continue
            for mode, data in r["qa"].items():
                ov = data["overall"]
                bl = data["by_lang"]
                fr_h5 = f"{bl['fr']['hit@5']:.1%}" if "fr" in bl else "n/a"
                ar_h5 = f"{bl['ar']['hit@5']:.1%}" if "ar" in bl else "n/a"
                lines.append(
                    f"| `{r['model']}` | {mode} | {ov['n']} | {ov['hit@1']:.1%} "
                    f"| {ov['hit@5']:.1%} | {ov['mrr@10']:.3f} | {fr_h5} | {ar_h5} |"
                )

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--passages",
        type=Path,
        default=ROOT / "data" / "fixtures" / "passages_20.jsonl",
        help="passage JSONL file or directory",
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=["BAAI/bge-m3", "microsoft/harrier-oss-v1-0.6b"],
        help="embedder models to compare",
    )
    ap.add_argument("--backend", choices=("onnx", "torch", "st"), default="torch")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--rrf-k", type=int, default=2)
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "vectors" / "bench")
    ap.add_argument("--labels", type=Path, default=ROOT / "eval" / "legal" / "labels_qa.jsonl")
    ap.add_argument(
        "--reranker",
        choices=("none", *sorted(RERANKERS)),
        default="none",
        help="optional ONNX cross-encoder reranker",
    )
    ap.add_argument("--verify-onnx-drift", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "bench_embed.md")
    ap.add_argument("--out-json", type=Path, default=ROOT / "data" / "bench_embed.json")
    args = ap.parse_args(argv)

    files = ji.discover_passage_files(args.passages)
    passages: list[Passage] = []
    for path in files:
        passages.extend(ji.load_passages_file(path))
    if not passages:
        raise FileNotFoundError(f"no passages loaded from {args.passages}")
    pool_stem = f"{args.passages.stem}_{len(passages)}"
    print(f"Loaded {len(passages)} passages from {args.passages}")

    bm25_enc = Bm25SparseEncoder(args.models_dir / "bm25")
    bm25 = InMemoryBM25(passages, bm25_enc)
    qa_items = load_qa_suite(args.labels, passages) if args.labels.is_file() else []
    print(f"QA labels matched in pool: {len(qa_items)}")

    reranker: OnnxReranker | None = None
    if args.reranker != "none":
        spec = RERANKERS[args.reranker]
        reranker = OnnxReranker(
            spec, args.models_dir / "reranker" / spec.slug, threads=args.threads
        )

    device = ji.resolve_device(args.device)
    results: list[dict[str, Any]] = []
    for model in args.models:
        print(f"\n=== Benchmarking {model} ({args.backend} on {device}) ===")
        backend = (
            "st"
            if (args.backend == "torch" and "embeddinggemma" in model.lower())
            else args.backend
        )
        res = benchmark_model(
            model,
            passages,
            bm25,
            qa_items=qa_items,
            cache_root=args.cache_dir,
            pool_stem=pool_stem,
            backend=backend,
            device=device,
            models_dir=args.models_dir,
            batch_size=args.batch_size,
            threads=args.threads,
            max_length=args.max_length,
            rrf_k=args.rrf_k,
            reranker=reranker,
            verify_onnx_drift=args.verify_onnx_drift,
        )
        results.append(res)

    md = render_markdown(results, pool_size=len(passages), rrf_k=args.rrf_k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

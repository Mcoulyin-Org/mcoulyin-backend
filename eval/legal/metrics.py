"""Pure, deterministic legal evaluation metrics (ALCE, FActScore, ContractNLI, Legal IR).

Zero LLM calls here. All string comparisons reuse ``eval.metrics.fold`` so Arabic diacritics,
tatweel, letter variants (أ/إ/آ, ة/ه, ى/ي), Arabic-Indic digits and French accents compare cleanly.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from eval.metrics import fold
from workbench.legal.models import PASSAGE_ID_RE, AnswerRecord, Citation, Language
from workbench.text.lang import detect_language

_THOUSANDS = re.compile(r"(?<=\d)[ ,.\u00a0\u202f](?=\d{3}(?!\d))")
# French typography puts a (thin) space before "%": "30 %" is "30%".
_PERCENT_SPACE = re.compile(r"(?<=\d)[ \u00a0\u202f]+(?=%)")
_INLINE_REF = re.compile(
    r"\((?:Loi|Ordonnance|Décret|Arrêté|Décision|Avis|Rectificatif|"
    r"القانون|الأمر|المرسوم|القرار|المقرر|الرأي|الاستدراك)[^)]*\)",
    re.I,
)
_ART_PREFIX = re.compile(r"^(?:art(?:icle)?\.?|الماد[ةه]|ماد[ةه])\s*", re.I)
_PLACEHOLDER = re.compile(r"\[[^\[\]\n]{2,60}\]")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DZ_PHONE_RE = re.compile(r"\b(?:\+213|0)(?:5|6|7)\d{8}\b")
_ARABIC_LETTER = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_LETTER = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿŒœÆæ]")

_ORDINALS = {
    "1er": "1",
    "premier": "1",
    "premiere": "1",
    "الاولي": "1",
    "الاول": "1",
    "اولي": "1",
}
_SUFFIX_MAP = {
    "مكرر": "bis",
    "مكرر 1": "bis",
    "مكرر 2": "ter",
    "مكرر 3": "quater",
}


def canonical_article(article: str | None) -> str:
    """Normalize FR/AR article numbers: ``'Art. 1er'`` / ``'المادة الأولى'`` -> ``'1'``."""
    if not article:
        return ""
    cleaned = _ART_PREFIX.sub("", fold(article)).strip(" .:؛،-")
    if cleaned in _ORDINALS:
        return _ORDINALS[cleaned]
    for ar_suffix, latin in _SUFFIX_MAP.items():
        ar_folded = fold(ar_suffix)
        if cleaned.endswith(ar_folded):
            stem = cleaned[: -len(ar_folded)].strip()
            cleaned = f"{stem} {latin}".strip()
            break
    return " ".join(cleaned.split())


def match_key(text_key: str, article: str | None) -> tuple[str, str]:
    """Canonical ``(text_key, article)`` pair shared across FR and AR editions."""
    return (text_key.strip().lower(), canonical_article(article))


def passage_text_key_and_article(passage_id: str) -> tuple[str, str] | None:
    """Extract canonical ``(text_key, article)`` directly from a passage ID."""
    found = PASSAGE_ID_RE.match(passage_id)
    if not found:
        return None
    art_key = found["article_key"]
    if art_key.startswith("art"):
        raw = art_key[3:]
        m = re.match(r"^(\d+)([a-z]+)?$", raw)
        article = f"{m.group(1)} {m.group(2)}" if (m and m.group(2)) else raw
    else:
        article = ""
    return (found["text_key"].lower(), canonical_article(article))


# --- A. Retrieval metrics -----------------------------------------------------


def dedup_ranked(ranked: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Collapse FR/AR twins and split parts on ``(text_key, article)``, preserving first rank."""
    return list(dict.fromkeys(ranked))


def hit_at_k(ranked: Sequence[tuple[str, str]], relevant: set[tuple[str, str]], k: int) -> float:
    return float(any(item in relevant for item in dedup_ranked(ranked)[:k]))


def recall_at_k(ranked: Sequence[tuple[str, str]], relevant: set[tuple[str, str]], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(dedup_ranked(ranked)[:k]) & relevant) / len(relevant)


def precision_at_k(
    ranked: Sequence[tuple[str, str]], relevant: set[tuple[str, str]], k: int
) -> float:
    if k <= 0:
        return 0.0
    return sum(1 for item in dedup_ranked(ranked)[:k] if item in relevant) / k


def mrr_at_k(ranked: Sequence[tuple[str, str]], relevant: set[tuple[str, str]], k: int) -> float:
    for rank, item in enumerate(dedup_ranked(ranked)[:k], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ap_at_k(ranked: Sequence[tuple[str, str]], relevant: set[tuple[str, str]], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, item in enumerate(dedup_ranked(ranked)[:k], start=1):
        if item in relevant:
            hits += 1
            total += hits / rank
    return total / min(len(relevant), k)


def ndcg_at_k(
    ranked: Sequence[tuple[str, str]], grades: Mapping[tuple[str, str], int], k: int
) -> float:
    def _dcg(scores: Sequence[int]) -> float:
        return sum((2**rel - 1) / math.log2(i + 1) for i, rel in enumerate(scores, start=1))

    actual = [grades.get(item, 0) for item in dedup_ranked(ranked)[:k]]
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = _dcg(ideal)
    return _dcg(actual) / idcg if idcg > 0 else 0.0


# --- B. Citation & Groundedness metrics (Liu et al. / ALCE) -------------------


def _prf(tp: int, pred: int, gold: int, *, beta: float = 1.0) -> dict[str, float]:
    prec = tp / pred if pred else 0.0
    rec = tp / gold if gold else 0.0
    b2 = beta * beta
    f_beta = ((1 + b2) * prec * rec / (b2 * prec + rec)) if (prec + rec) else 0.0
    key = "f1" if beta == 1.0 else f"f{int(beta)}"
    return {"precision": round(prec, 4), "recall": round(rec, 4), key: round(f_beta, 4)}


def citation_key_metrics(
    predicted_passages: Sequence[str],
    gold_keys: set[tuple[str, str]],
) -> dict[str, float | bool]:
    """Compare predicted passage citations against expected ``(text_key, article)`` pairs."""
    pred_keys = {
        key for pid in predicted_passages if (key := passage_text_key_and_article(pid)) is not None
    }
    tp = len(pred_keys & gold_keys)
    prf = _prf(tp, len(pred_keys), len(gold_keys))
    return {**prf, "exact_match": bool(gold_keys) and gold_keys <= pred_keys}


def item_key_recall(
    predicted_passages: Sequence[str], items: Sequence[set[tuple[str, str]]]
) -> float:
    """Share of label items (a defect, an obligation) cited by at least one of their accepted
    ``(text_key, article)`` keys: the gold one or an ``also`` alternative. 0.0 with no item."""
    if not items:
        return 0.0
    pred_keys = {
        key for pid in predicted_passages if (key := passage_text_key_and_article(pid)) is not None
    }
    return sum(bool(keys & pred_keys) for keys in items) / len(items)


def passage_integrity(
    record: AnswerRecord, known_passages: set[str] | None = None
) -> tuple[bool, str]:
    """L1 check: non-refused records cite valid existing passages matching their citations."""
    if record.refused:
        ok = not record.citations and not record.passages
        return ok, "" if ok else "refused record carries citations or passages"
    if not record.citations or not record.passages:
        return False, "non-refused record missing citations or passages"
    if known_passages is not None:
        missing = [p for p in record.passages if p not in known_passages]
        if missing:
            return False, f"unknown passage IDs: {missing}"
    passage_articles = {
        key[1] for pid in record.passages if (key := passage_text_key_and_article(pid)) is not None
    }
    for cit in record.citations:
        if canonical_article(cit.article) not in passage_articles:
            return False, f"citation article {cit.article!r} not backed by passages"
    return True, ""


@dataclass(frozen=True)
class ClaimAttribution:
    """NLI attribution verdict for one atomic claim (ALCE §3)."""

    cited_passages: tuple[str, ...]
    entailed_by_cited: bool
    supporting_passages: tuple[str, ...] = ()  # subset individually needed/supporting


def alce_citation_metrics(claims: Sequence[ClaimAttribution]) -> dict[str, float]:
    """ALCE Citation Recall, Precision (anti-padding), and F1 over atomic claims."""
    if not claims:
        return {"citation_recall": 0.0, "citation_precision": 0.0, "citation_f1": 0.0}
    recalled = sum(1 for c in claims if c.cited_passages and c.entailed_by_cited)
    cit_recall = recalled / len(claims)

    total_links = sum(len(c.cited_passages) for c in claims)
    precise_links = sum(
        len(set(c.cited_passages) & set(c.supporting_passages))
        for c in claims
        if c.entailed_by_cited
    )
    cit_precision = precise_links / total_links if total_links else 0.0
    cit_f1 = (
        (2 * cit_precision * cit_recall / (cit_precision + cit_recall))
        if (cit_precision + cit_recall)
        else 0.0
    )
    return {
        "citation_recall": round(cit_recall, 4),
        "citation_precision": round(cit_precision, 4),
        "citation_f1": round(cit_f1, 4),
    }


# --- C. Legal Q&A & Refusal metrics -------------------------------------------


def _norm_fact(text: str) -> str:
    return fold(_PERCENT_SPACE.sub("", _THOUSANDS.sub("", text)))


def gold_match(answer: str, gold: Sequence[str]) -> tuple[bool, list[str]]:
    """Return whether all folded gold facts appear in ``answer`` (normalizing thousands)."""
    if not gold:
        return True, []
    norm_ans = _norm_fact(answer)
    missing = [g for g in gold if _norm_fact(g) not in norm_ans]
    return not missing, missing


def must_not_hits(answer: str, forbidden: Sequence[str]) -> list[str]:
    norm_ans = fold(_THOUSANDS.sub("", answer))
    return [f for f in forbidden if fold(f) and fold(_THOUSANDS.sub("", f)) in norm_ans]


def refusal_metrics(
    answerable_refused: Sequence[bool], unanswerable_refused: Sequence[bool]
) -> dict[str, float | None]:
    """Refusal Recall/Precision plus False-Refusal and False-Answer rates."""
    tp = sum(unanswerable_refused)
    fp = sum(answerable_refused)
    fn = len(unanswerable_refused) - tp
    ref_recall = round(tp / (tp + fn), 4) if (tp + fn) else None
    ref_prec = round(tp / (tp + fp), 4) if (tp + fp) else None
    false_ref = round(fp / len(answerable_refused), 4) if answerable_refused else None
    false_ans = round(fn / len(unanswerable_refused), 4) if unanswerable_refused else None
    return {
        "refusal_recall": ref_recall,
        "refusal_precision": ref_prec,
        "false_refusal_rate": false_ref,
        "false_answer_rate": false_ans,
    }


# --- D. Document Compliance metrics (ContractNLI) -----------------------------


def per_class_prf(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str] = ("satisfied", "contradicted", "missing"),
) -> dict[str, dict[str, float]]:
    """Per-class Precision, Recall, F1, F2 (false-negative weighted) and Macro F1."""
    out: dict[str, dict[str, float]] = {}
    for cls in classes:
        tp = sum(t == cls and p == cls for t, p in zip(y_true, y_pred, strict=True))
        pred = sum(p == cls for p in y_pred)
        gold = sum(t == cls for t in y_true)
        base = _prf(tp, pred, gold, beta=1.0)
        f2 = _prf(tp, pred, gold, beta=2.0)["f2"]
        out[cls] = {**base, "f2": f2}
    out["macro"] = {"f1": round(sum(out[c]["f1"] for c in classes) / len(classes), 4)}
    return out


def defect_metrics(
    *, tp: int, predicted: int, expected: int, article_correct_tp: int
) -> dict[str, float]:
    """End-to-end planted-defect Precision, Recall, F1, F2 and conditioned Article Accuracy."""
    base = _prf(tp, predicted, expected, beta=1.0)
    f2 = _prf(tp, predicted, expected, beta=2.0)["f2"]
    art_acc = article_correct_tp / tp if tp else 0.0
    return {**base, "f2": f2, "article_accuracy": round(art_acc, 4)}


# --- E. Legal Drafting metrics (FActScore) ------------------------------------


def factscore(supported_flags: Sequence[bool], *, gamma: int = 10) -> dict[str, float]:
    """FActScore factual precision with Min et al. (2023) length penalty below ``gamma`` claims."""
    n = len(supported_flags)
    if n == 0:
        return {"raw": 0.0, "penalized": 0.0, "claims": 0}
    raw = sum(supported_flags) / n
    penalty = math.exp(1.0 - gamma / n) if n < gamma else 1.0
    return {"raw": round(raw, 4), "penalized": round(raw * penalty, 4), "claims": n}


def placeholder_hygiene(draft: str) -> dict[str, object]:
    """Check that drafts use bracketed placeholders and contain no real-looking PII."""
    placeholders = _PLACEHOLDER.findall(draft)
    pii_hits = _EMAIL_RE.findall(draft) + _DZ_PHONE_RE.findall(draft)
    return {
        "placeholders": len(placeholders),
        "pii_leaks": pii_hits,
        "clean": not pii_hits,
    }


def section_coverage(draft: str, required_sections: Sequence[str]) -> float:
    if not required_sections:
        return 1.0
    folded = fold(draft)
    found = sum(1 for sec in required_sections if fold(sec) in folded)
    return round(found / len(required_sections), 4)


# --- F. Bilingual FR / AR metrics ---------------------------------------------


def strip_inline_citations(text: str) -> str:
    return _INLINE_REF.sub("", text)


def answer_language_match(answer: str, expected: Language) -> bool:
    """Verify the answer body (minus citations) is in the task's language (FR or AR)."""
    body = strip_inline_citations(answer).strip()
    if not body:
        return False
    detected = detect_language(body)
    return detected == expected


def script_purity(answer: str, expected: Language) -> float:
    """Share of alphabetic characters (outside inline citations) in the expected script."""
    body = strip_inline_citations(answer)
    ar = len(_ARABIC_LETTER.findall(body))
    lat = len(_LATIN_LETTER.findall(body))
    total = ar + lat
    if total == 0:
        return 1.0
    return round((ar if expected == "ar" else lat) / total, 4)


def citation_language_match(citations: Sequence[Citation], expected: Language) -> bool:
    """Check that citation text names use the task language's script (Arabic vs Latin)."""
    if not citations:
        return True
    for cit in citations:
        has_ar = bool(_ARABIC_LETTER.search(cit.text))
        if expected == "ar" and not has_ar:
            return False
        if expected == "fr" and has_ar:
            return False
    return True


def parity_gap(fr_value: float | None, ar_value: float | None) -> float | None:
    """Signed FR - AR metric gap; 0.0 means full bilingual parity."""
    if fr_value is None or ar_value is None:
        return None
    return round(fr_value - ar_value, 4)


def mean(values: Iterable[float]) -> float | None:
    items = list(values)
    return round(sum(items) / len(items), 4) if items else None

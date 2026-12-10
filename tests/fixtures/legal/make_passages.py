"""Generate ``passages.jsonl``, a small fictional gazette for the agent tests. From the repo root:

    uv run python tests/fixtures/legal/make_passages.py

Every text here is invented. The text numbers (25-9001, 25-9002) are far above any real
yearly count, and each title says the text is fictional. Real gazette content arrives with
P1's ``passages_20.jsonl`` fixture (H2). The output is committed, so tests never regenerate it.

What it covers: FR and AR editions linked by ``twin_id``, a preamble (article None), article
"1" printed as "1er" / "الأولى", an article "12 bis", an article split into two parts, a text
that amends another (``amends``), and an unnumbered arrêté with no Arabic twin.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from workbench.legal.models import Passage, article_key, joradp_url, make_passage_id

OUT = Path(__file__).resolve().parent / "passages.jsonl"

YEAR, ISSUE, ISSUE_DATE = 2025, 90, "2025-11-16"
FICTIONAL = " (texte fictif pour les tests)"
FICTIONAL_AR = " (نص وهمي للاختبارات)"

# text_key -> per-edition heading, citation form, signature date, type, number, amends
TEXTS = {
    "loi-25-9001": {
        "text_type": "loi",
        "text_number": "25-9001",
        "text_date": "2025-11-10",
        "amends": [],
        "F": (
            "Loi n° 25-9001 du 10 novembre 2025 relative au contrat de travail" + FICTIONAL,
            "Loi n° 25-9001",
        ),
        "A": (
            "القانون رقم 25-9001 المؤرخ في 10 نوفمبر 2025 المتعلق بعقد العمل" + FICTIONAL_AR,
            "القانون رقم 25-9001",
        ),
    },
    "dex-25-9002": {
        "text_type": "decret_executif",
        "text_number": "25-9002",
        "text_date": "2025-11-12",
        "amends": ["loi-25-9001"],
        "F": (
            "Décret exécutif n° 25-9002 du 12 novembre 2025 modifiant et complétant les "
            "modalités d'application de la loi n° 25-9001" + FICTIONAL,
            "Décret exécutif n° 25-9002",
        ),
        "A": (
            "المرسوم التنفيذي رقم 25-9002 المؤرخ في 12 نوفمبر 2025 يعدل ويتمم كيفيات تطبيق "
            "القانون رقم 25-9001" + FICTIONAL_AR,
            "المرسوم التنفيذي رقم 25-9002",
        ),
    },
    "arr-20251113-1": {
        "text_type": "arrete",
        "text_number": None,
        "text_date": "2025-11-13",
        "amends": [],
        "F": (
            "Arrêté du 13 novembre 2025 fixant le modèle du registre du personnel" + FICTIONAL,
            "Arrêté du 13 novembre 2025",
        ),
    },
}

# Section headings as each edition prints them; ARTICLES names them in French.
SECTIONS_AR = {
    "Chapitre 1 — Dispositions générales": "الفصل الأول — أحكام عامة",
    "Chapitre 2 — Contrat à durée déterminée": "الفصل الثاني — عقد العمل محدد المدة",
    "Chapitre 3 — Rupture du contrat": "الفصل الثالث — إنهاء عقد العمل",
}

# (text_key, article, part, part_count, page, section_path, {edition: (label, text)})
ARTICLES = [
    (
        "loi-25-9001",
        None,
        0,
        1,
        3,
        [],
        {
            "F": (
                "Préambule",
                "Le Président de la République, Vu la Constitution ; "
                "Après adoption par le Parlement, Promulgue la loi dont la teneur suit :",
            ),
            "A": (
                "الديباجة",
                "إن رئيس الجمهورية، بناء على الدستور، وبعد مصادقة البرلمان، "
                "يصدر القانون الآتي نصه:",
            ),
        },
    ),
    (
        "loi-25-9001",
        "1",
        0,
        1,
        3,
        ["Chapitre 1 — Dispositions générales"],
        {
            "F": (
                "Art. 1er",
                "Art. 1er. — La présente loi a pour objet de fixer les règles "
                "applicables au contrat de travail.",
            ),
            "A": (
                "المادة الأولى",
                "المادة الأولى: يهدف هذا القانون إلى تحديد القواعد المطبقة على عقد العمل.",
            ),
        },
    ),
    (
        "loi-25-9001",
        "5",
        0,
        1,
        4,
        ["Chapitre 2 — Contrat à durée déterminée"],
        {
            "F": (
                "Art. 5",
                "Art. 5. — Le contrat de travail à durée déterminée ne peut "
                "excéder vingt-quatre (24) mois, renouvellements compris.",
            ),
            "A": (
                "المادة 5",
                "المادة 5: لا يمكن أن تتجاوز مدة عقد العمل محدد المدة أربعة "
                "وعشرين (24) شهرا، بما في ذلك التجديدات.",
            ),
        },
    ),
    (
        "loi-25-9001",
        "12 bis",
        0,
        1,
        4,
        ["Chapitre 2 — Contrat à durée déterminée"],
        {
            "F": (
                "Art. 12 bis",
                "Art. 12 bis. — La période d'essai ne peut excéder six (6) "
                "mois pour les cadres et trois (3) mois pour les autres travailleurs.",
            ),
            "A": (
                "المادة 12 مكرر",
                "المادة 12 مكرر: لا يمكن أن تتجاوز فترة التجربة ستة (6) "
                "أشهر بالنسبة للإطارات وثلاثة (3) أشهر بالنسبة للعمال الآخرين.",
            ),
        },
    ),
    (
        "loi-25-9001",
        "20",
        0,
        2,
        5,
        ["Chapitre 3 — Rupture du contrat"],
        {
            "F": (
                "Art. 20",
                "Art. 20. — Le licenciement pour faute grave est prononcé après "
                "un entretien préalable, dont le travailleur est convoqué par écrit.",
            ),
            "A": (
                "المادة 20",
                "المادة 20: يقرر التسريح بسبب خطأ جسيم بعد مقابلة مسبقة "
                "يستدعى إليها العامل كتابيا.",
            ),
        },
    ),
    (
        "loi-25-9001",
        "20",
        1,
        2,
        5,
        ["Chapitre 3 — Rupture du contrat"],
        {
            "F": (
                "Art. 20",
                "Le délai entre la convocation et l'entretien ne peut être "
                "inférieur à huit (8) jours.",
            ),
            "A": ("المادة 20", "لا يمكن أن تقل المدة بين الاستدعاء والمقابلة عن ثمانية (8) أيام."),
        },
    ),
    (
        "dex-25-9002",
        "3",
        0,
        1,
        9,
        [],
        {
            "F": (
                "Art. 3",
                "Art. 3. — Les dispositions de l'article 5 de la loi n° 25-9001 "
                "sont modifiées : la durée maximale du contrat à durée déterminée est "
                "portée à trente-six (36) mois.",
            ),
            "A": (
                "المادة 3",
                "المادة 3: تعدل أحكام المادة 5 من القانون رقم 25-9001: ترفع "
                "المدة القصوى لعقد العمل محدد المدة إلى ستة وثلاثين (36) شهرا.",
            ),
        },
    ),
    (
        "arr-20251113-1",
        "2",
        0,
        1,
        12,
        [],
        {
            "F": (
                "Art. 2",
                "Art. 2. — Le registre du personnel est tenu sur support papier "
                "ou électronique et conservé pendant dix (10) ans.",
            ),
        },
    ),
]


def _passage(edition, text_key, article, part, part_count, page, section_path, label, text):
    meta = TEXTS[text_key]
    title, citation_text = meta[edition]
    stem = f"{edition}{YEAR}{ISSUE:03d}"
    art_key = article_key(article)
    twin_edition = "A" if edition == "F" else "F"
    if edition == "A":
        section_path = [SECTIONS_AR[s] for s in section_path]
    header = " > ".join([citation_text, *section_path, label])
    return Passage(
        passage_id=make_passage_id(edition, YEAR, ISSUE, text_key, art_key, part),
        text=text,
        embed_text=f"{header}\n{text}",
        language="fr" if edition == "F" else "ar",
        edition=edition,
        issue_year=YEAR,
        issue_number=ISSUE,
        issue_date=ISSUE_DATE,
        text_type=meta["text_type"],
        text_number=meta["text_number"],
        text_date=meta["text_date"],
        text_key=text_key,
        text_title=title,
        citation_text=citation_text,
        article=article,
        article_label=label,
        part=part,
        part_count=part_count,
        section_path=tuple(section_path),
        page_start=page,
        page_end=page,
        pdf_file=f"{stem}.pdf",
        source_url=joradp_url(edition, YEAR, ISSUE, page),
        pdf_sha256=hashlib.sha256(stem.encode()).hexdigest(),
        amends=tuple(meta["amends"]),
        twin_id=(
            make_passage_id(twin_edition, YEAR, ISSUE, text_key, art_key, part)
            if twin_edition in meta
            else None
        ),
        extraction="text",
        token_count=len(text.split()),
        chunker_version=1,
    )


def build() -> list[Passage]:
    passages = []
    for edition in ("F", "A"):
        for text_key, article, part, count, page, path, by_edition in ARTICLES:
            if edition in by_edition:
                label, text = by_edition[edition]
                passages.append(
                    _passage(edition, text_key, article, part, count, page, path, label, text)
                )
    return passages


def main() -> None:
    lines = [p.model_dump_json() for p in build()]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} passages to {OUT}")


if __name__ == "__main__":
    main()

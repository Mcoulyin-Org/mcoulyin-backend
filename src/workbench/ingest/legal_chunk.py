"""Structure-aware chunking of a Journal Officiel issue into citable passages (PRD FR-2).

An issue is a list of texts (laws, decrees, orders …); a text is a heading, a preamble (the
"Vu …" / "بمقتضى …" visas, up to "Décrète :" / "يرسم ما يأتي :"), articles, optional annexes
and a signature. One passage is one article, or one part of a long article, or a text's
preamble, annex or body (texts without articles: individual nominations). The text's heading
and the Titre/Chapitre/Section the article sits in are carried as metadata and prefixed to the
passage's ``embed_text`` ("header first"), so retrieval finds an article by its text's subject;
the answer layer then expands a hit to its whole article and text (parent).

Input is the page text of ``gazette_layout`` (reading order, running header first on each
page); everything here is pure and deterministic. Two rules the data taught us:

- amending texts quote the new wording of other articles ("« Art. 9. — …" / "المادة 9 : …"
  after a line ending in ":"); a quoted article stays inside the amending article;
- the sommaire (pages starting "SOMMAIRE" / "فهرس") lists the texts with their pages; it is
  not indexed but returned for the cross-check.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import date

from workbench.legal.dates import first_date, fold_ar
from workbench.legal.models import TYPE_CODES, article_key
from workbench.text.normalize import join_number_spaces, rejoin_hyphens

CHUNKER_VERSION = 2
# Long articles are split into parts of at most this many embedder tokens (the embedder/reranker
# read 512; jo_build also subtracts the header's tokens so embed_text never truncates).
MAX_PART_TOKENS = 400
# A text heading is at most this many lines (the longest seen run ~8).
MAX_HEADING_LINES = 12

# --- text headings ---------------------------------------------------------------------------

# (pattern at line start, text_type). Longest first: "Décret exécutif" before "Décret".
_FR_TYPES = [
    (r"Loi organique", "loi_organique"),
    (r"Loi", "loi"),
    (r"Ordonnances?", "ordonnance"),
    (r"D[ée]crets? pr[ée]sidentiels?", "decret_presidentiel"),
    (r"D[ée]crets? ex[ée]cutifs?", "decret_executif"),
    (r"D[ée]crets? l[ée]gislatifs?", "decret_legislatif"),
    (r"Arr[êe]t[ée]s? interminist[ée]riels?", "arrete_interministeriel"),
    (r"Arr[êe]t[ée]s?", "arrete"),
    (r"D[ée]cisions?", "decision"),
    (r"Avis", "avis"),
    (r"Rectificatifs?", "rectificatif"),
    (r"(?:Instruction|Circulaire|D[ée]lib[ée]ration|Proclamation|R[èe]glement)s?", "autre"),
]
# Matched on folded Arabic (no alef variants, no shadda).
_AR_TYPES = [
    (r"قانون عضوي", "loi_organique"),
    (r"قانون", "loi"),
    (r"امر|اوامر|امران", "ordonnance"),
    (r"مراسيم رئاسية|مرسومان رئاسيان|مرسوم رئاسي", "decret_presidentiel"),
    (r"مراسيم تنفيذية|مرسومان تنفيذيان|مرسوم تنفيذي", "decret_executif"),
    (r"مرسوم تشريعي", "decret_legislatif"),
    (r"قرارات وزارية مشتركة|قراران وزاريان مشتركان|قرار وزاري مشترك", "arrete_interministeriel"),
    (r"قرارات|قراران|قرار", "arrete"),
    (r"مقررات|مقرران|مقرر", "decision"),
    (r"اراء|راي", "avis"),
    (r"استدراك", "rectificatif"),
    (r"تعليمة|منشور|مداولة|اعلان|نظام", "autre"),
]
# A heading names its date ("du 8 Chaoual 1442" / "مؤرخ في"), "n°" / "رقم", or both, right
# after the type: this is what tells a heading from a sentence that starts with "Arrêté".
_FR_TYPE_GROUP = "|".join(p for p, _ in _FR_TYPES)
_FR_HEADING = re.compile(
    r"^(?P<type>" + _FR_TYPE_GROUP + r")\b\s*"
    r"(?P<numblock>(?:n°\s*[\dA-Za-z./\s\-–]{2,30}?|\d{2}\s*[-–]\s*\d{1,4})\s*)?"
    r"(?:du|des)\s+(?!\.{3})(?P<after>\S+)",
    re.IGNORECASE,
)
_FR_RECTIFICATIF = re.compile(r"^Rectificatifs?\s+(?:au|à\s+l[a'’]|aux|du|des)\b", re.IGNORECASE)
_FR_CONSTITUTION = re.compile(r"^CONSTITUTION\s*$")
_FR_CONSTITUTION_SUB = re.compile(r"REPUBLIQUE ALGERIENNE", re.IGNORECASE)
_AR_TYPE_GROUP = "|".join(p for p, _ in _AR_TYPES)
_AR_HEADING = re.compile(
    r"^(?P<type>" + _AR_TYPE_GROUP + r")\s+"
    r"(?P<numblock>رقم\s*[\d\s\-–/.أ-ي]{1,25}?\s*)?"
    r"(?:ال)?(?:مؤرخ|مؤرخة|مؤرخان|مؤرختان)(?!\s+في\s*\.{3})"
)
# Bold headings are often letter-spaced ("قرا را ت مؤرّخة"): the same heading, spaces ignored.
_AR_HEADING_TIGHT = re.compile(
    r"^(" + "|".join(p.replace(" ", "") for p, _ in _AR_TYPES) + r")"
    r"(?:رقم[\d\-–/.]+)?(?:ال)?مؤرخ(?!في\.{3})"
)
_AR_RECTIFICATIF = re.compile(
    r"^استدراك(?:\s+(?:متعلق|ل|ب|مؤرخ|المرسوم|القرار|القانون|الامر)|\s*$)"
)
_AR_CONSTITUTION = re.compile(r"^دستور\s*$")
_AR_CONSTITUTION_SUB = re.compile(r"الجمهورية الجزائرية")
_FR_NUMBER = re.compile(r"(?:n°\s*)?(\d{2})\s*[-–]\s*(\d{1,4})")
_AR_NUMBER = re.compile(r"رقم\s*(\d{1,4})\s*[-–]\s*(\d{1,4})")
# Own-number prefix: only match the text's own number BEFORE "du"/"des" or "مؤرخ"/"المؤرخ" so
# an unnumbered Arrêté never steals the number of a decree referenced later in its title.
_FR_OWN_NUM_PREFIX = re.compile(
    r"^(?:" + _FR_TYPE_GROUP + r")\b\s*(?:n°\s*)?(\d{2})\s*[-–]\s*(\d{1,4})\b", re.IGNORECASE
)
_AR_OWN_NUM_PREFIX = re.compile(
    r"^(?:" + _AR_TYPE_GROUP + r")\s+رقم\s*(\d{1,4})\s*[-–]\s*(\d{1,4})\b"
)
_AR_OWN_NUM_TIGHT = re.compile(
    r"^(?:" + "|".join(p.replace(" ", "") for p, _ in _AR_TYPES) + r")رقم(\d{1,4})[-–](\d{1,4})"
)
# What a text says it modifies: "modifiant et complétant le décret exécutif n° 19-232",
# "يعدل ويتمم المرسوم التنفيذي رقم 19–232".
_FR_AMENDS = re.compile(
    r"(?:modifiant|compl[ée]tant|abrogeant)(?:\s+et\s+(?:modifiant|compl[ée]tant))?\s+"
    r"(?:les\s+dispositions\s+de\s+)?(?:l['’]|le\s+|la\s+)?"
    r"(loi organique|loi|ordonnance|d[ée]cret pr[ée]sidentiel|d[ée]cret ex[ée]cutif|"
    r"d[ée]cret l[ée]gislatif|arr[êe]t[ée] interminist[ée]riel|arr[êe]t[ée])\s*n°\s*"
    r"(\d{2})\s*[-–]\s*(\d{1,4})",
    re.IGNORECASE,
)
_AR_AMENDS = re.compile(
    r"(?:يعدل|يتمم|يلغي)(?:\s+و(?:يتمم|يعدل))?\s+"
    r"(القانون العضوي|القانون|الامر|المرسوم الرئاسي|المرسوم التنفيذي|المرسوم التشريعي|"
    r"القرار الوزاري المشترك|القرار)\s*رقم\s*(\d{1,4})\s*[-–]\s*(\d{1,4})"
)
_FR_AMENDED_TYPES = {
    "loi organique": "loi_organique", "loi": "loi", "ordonnance": "ordonnance",
    "decret presidentiel": "decret_presidentiel", "decret executif": "decret_executif",
    "decret legislatif": "decret_legislatif",
    "arrete interministeriel": "arrete_interministeriel", "arrete": "arrete",
}  # fmt: skip
_AR_AMENDED_TYPES = {
    "القانون العضوي": "loi_organique", "القانون": "loi", "الامر": "ordonnance",
    "المرسوم الرئاسي": "decret_presidentiel", "المرسوم التنفيذي": "decret_executif",
    "المرسوم التشريعي": "decret_legislatif", "القرار الوزاري المشترك": "arrete_interministeriel",
    "القرار": "arrete",
}  # fmt: skip

# How citations name a text (PRD FR-4): type + number, in the task's language.
FR_LABELS = {
    "loi": "Loi", "loi_organique": "Loi organique", "ordonnance": "Ordonnance",
    "decret_presidentiel": "Décret présidentiel", "decret_executif": "Décret exécutif",
    "decret_legislatif": "Décret législatif", "arrete": "Arrêté",
    "arrete_interministeriel": "Arrêté interministériel", "decision": "Décision",
    "avis": "Avis", "rectificatif": "Rectificatif", "autre": "Texte",
}  # fmt: skip
AR_LABELS = {
    "loi": "القانون", "loi_organique": "القانون العضوي", "ordonnance": "الأمر",
    "decret_presidentiel": "المرسوم الرئاسي", "decret_executif": "المرسوم التنفيذي",
    "decret_legislatif": "المرسوم التشريعي", "arrete": "القرار",
    "arrete_interministeriel": "القرار الوزاري المشترك", "decision": "المقرر",
    "avis": "الرأي", "rectificatif": "الاستدراك", "autre": "النص",
}  # fmt: skip
_FR_MONTH_NAMES = [
    "janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre",
    "octobre", "novembre", "décembre",
]  # fmt: skip
_AR_MONTH_NAMES = [
    "يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "غشت", "سبتمبر", "أكتوبر",
    "نوفمبر", "ديسمبر",
]  # fmt: skip

# --- inside a text ------------------------------------------------------------------------

# The line that ends the preamble.
_FR_ENACT = re.compile(
    r"^(?:D[ée]cr[èe]te|D[ée]cide|D[ée]cident|Arr[êe]te|Arr[êe]tent|Ordonne|Proclame"
    r"|Promulgue la loi dont la teneur suit|Le Parlement a adopt[ée].*)\s*:?\s*$"
)
_AR_ENACT = re.compile(r"(?:ما\s+ياتي|الاتي\s+نصه|ما\s+يلي)\s*:?\s*$")
# Article headings at line start; an opening quote marks a quoted (amended) article.
_FR_ARTICLE = re.compile(
    r"^(?P<quote>[«\"“]\s*)?(?P<label>(?:Art\.|Article)\s*(?P<num>1er|unique|\d+)"
    r"(?:\.?\s*(?P<suffix>bis|ter|quater|quinquies|sexies|septies|octies|nonies|decies|"
    r"undecies|duodecies|terdecies|quaterdecies|quindecies|sexdecies|septdecies|"
    r"octodecies|novodecies|vicies|unvicies))?)"
    r"(?:\s*\.\s*(?:[—–-]\s*)?|\s*[—–:]\s*)",  # "Art. 5. —", "Art. 5.", "Article unique :"
    re.IGNORECASE,
)
# Bold headings can be letter-spaced ("الماد ة 2 :"), so letters may be spaced.
_AR_ARTICLE = re.compile(
    r"^(?P<quote>[«\"“”']+\s*)?(?P<label>ا\s*ل\s*م\s*ا\s*د\s*ة\s+"
    r"(?P<num>\d+|ا\s*ل\s*ا\s*و\s*ل\s*ى|ا\s*ل\s*و\s*ح\s*ي\s*د\s*ة)"
    r"(?:\s+(?P<suffix>م\s*ك\s*ر\s*ر)(?:\s*(?P<rank>\d+|[أابجدهو]))?)?)\s*:\s*"
)
_AR_SUFFIXES = {
    None: "bis",
    "1": "bis",
    "2": "ter",
    "3": "quater",
    "4": "quinquies",
    "5": "sexies",
    "6": "septies",
    "7": "octies",
    "8": "nonies",
    "9": "decies",
    "10": "undecies",
    "11": "duodecies",
    "12": "terdecies",
    "13": "quaterdecies",
    "14": "quindecies",
    "15": "sexdecies",
    "16": "septdecies",
    "17": "octodecies",
    "18": "novodecies",
    "19": "vicies",
    "20": "unvicies",
    "ا": "bisa",
    "أ": "bisa",
    "ب": "bisb",
    "ج": "bisc",
    "د": "bisd",
    "ه": "bise",
    "و": "bisf",
}
_FR_SECTION = re.compile(
    r"^(LIVRE|Livre|TITRE|Titre|CHAPITRE|Chapitre|SECTION|Section|Sous-section|SOUS-SECTION)"
    r"\s+(?:[IVXLC]+|\d+|1er|premier|PREMIER|unique|UNIQUE)\b"
)
_FR_SECTION_LEVEL = {"livre": 0, "titre": 1, "chapitre": 2, "section": 3, "sous-section": 4}
_AR_SECTION = re.compile(r"^(الكتاب|الباب|الفصل|القسم|الفرع)\s+\S+")
_AR_SECTION_LEVEL = {"الكتاب": 0, "الباب": 1, "الفصل": 2, "القسم": 3, "الفرع": 4}
_FR_SIGNATURE = re.compile(r"^Fait\s+[àa]\s+\S+")
_AR_SIGNATURE = re.compile(r"^حرر\s+ب")
_FR_ANNEX = re.compile(r"^(?:ETAT\s+)?ANNEXES?\b|^Annexes?\b")
_AR_ANNEX = re.compile(r"^(?:ال)?ملحق|^جدول\s+ملحق")
# Content that legitimately follows a text's signature (conventions, charters, schedules).
_FR_POST_SIG_RESUME = re.compile(
    r"^(?:PREAMBULE|CONVENTION|ACCORD|STATUTS?|CAHIER DES CHARGES|REGLEMENT INTERIEUR|"
    r"TABLEAU|ETAT\s+[«\"“]?[A-Z]|PROTOCOLE|CHARTE)\b",
    re.IGNORECASE,
)
_AR_POST_SIG_RESUME = re.compile(
    r"^(?:الديباجة|اتفاقية|اتفاق|دفتر الشروط|النظام الداخلي|القانون الاساسي|"
    r"جدول|الجدول|بروتوكول|ميثاق)\b"
)
# A signatory block is at most this many short lines; longer prose after a signature is content.
MAX_SIGNATURE_LINES = 5
MAX_SIGNATURE_LINE_LEN = 90
_SOMMAIRE = re.compile(r"^(SOMMAIRE|فهرس)")
# A sommaire entry ends with dot leaders and the page number: "…….. 12".
_SOMMAIRE_ENTRY = re.compile(r"\.{4,}\s*\d{1,3}\s*$")
# The running header (page number, title, two dates) is at most this many lines.
MAX_HEADER_LINES = 5
_RUNNING_HEADER = re.compile(r"JOURNAL OFFICIEL|الجريدة الرسمية")
# Separator lines between texts ("————", "★", the 2020-2024 Arabic backtick rules).
# The newer issues use a lone ornament glyph that PDFium reads as "H".
_SEPARATOR = re.compile(r"^[\s—–\-_`´ـ★*~=H•.]{3,}$|^[★*•◆■H]{1,2}$")
# All-caps banners (DECRETS, MINISTERE DE …) / Arabic banners (مراسيم، وزارة …) between texts.
_FR_BANNER = re.compile(r"^[A-ZÀ-Ý0-9'’ ,.\-–()]+$")
_AR_BANNER = re.compile(r"^(?:مراسيم|قرارات|مقررات|اراء|قوانين|اوامر|وزارة|وزارات|رئاسة|الوزارة)\b")


@dataclass(frozen=True)
class Line:
    page: int  # 1-based PDF page
    text: str


@dataclass
class Piece:
    """A future passage (before token splitting): an article, preamble, annex or body."""

    kind: str  # "article" | "pre" | "annex" | "body"
    lines: list[Line]
    article: str | None = None  # "5", "1", "5 bis"
    label: str = ""  # as printed: "Art. 5", "المادة 5"
    index: int = 0  # annex number
    section_path: tuple[str, ...] = ()


@dataclass
class Text:
    """One legal text of an issue, with its heading metadata and its pieces."""

    heading: list[Line]
    text_type: str
    number: str | None
    text_date: date | None
    amends: list[str]
    banner: str  # the ministry or section banner above it, if any
    pieces: list[Piece] = field(default_factory=list)

    @property
    def title(self) -> str:
        return " ".join(line.text for line in self.heading)


@dataclass
class Issue:
    texts: list[Text]
    sommaire: list[Line]


def fold(text: str, language: str) -> str:
    """Matching form only: Arabic folded (NFKC, digits, no marks); French NFKC."""
    if language == "ar":
        return fold_ar(text)
    return unicodedata.normalize("NFKC", text)


def clean(text: str, language: str) -> str:
    """Stored passage text: faithful, minus PDF artefacts (CLAUDE.md: Arabic NFKC)."""
    text = text.replace("\x02", "-")  # PDFium's marker for a hyphen at a line end
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c)[0] != "C")
    if language == "ar":
        text = unicodedata.normalize("NFKC", text)
    else:
        text = join_number_spaces(unicodedata.normalize("NFC", text))
    return text


# --- pages → lines ----------------------------------------------------------------------------


def _sommaire_cutoff(lines: list[Line], language: str) -> int:
    """Index of the last sommaire line on a page starting with SOMMAIRE / فهرس.

    Stops before any body enacting line, article heading or separator once entries have ended,
    so a dot-leader table later on the same page never pulls legal articles into the sommaire.
    If the page has no dot-leader entries and no body text (e.g. a 1-text cover sommaire),
    the entire page is sommaire.
    """
    enact = _FR_ENACT if language == "fr" else _AR_ENACT
    last_entry = -1
    has_body = False
    for i, ln in enumerate(lines):
        t = ln.text
        if not t:
            continue
        f = fold(t, language)
        if _SOMMAIRE_ENTRY.search(t):
            if not has_body:
                last_entry = i
            continue
        if enact.search(f) or (_article_heading(t, language) is not None):
            has_body = True
            break
        if last_entry >= 0 and _is_separator(t):
            has_body = True
            break
    if last_entry >= 0:
        return last_entry
    # No dot-leader entries on this SOMMAIRE page: if it has no enacting clause or articles,
    # the entire page is a short sommaire (e.g. a single-law Finance Law issue).
    return -1 if has_body else len(lines) - 1


def page_lines(pages: list[str], language: str) -> tuple[list[Line], list[Line]]:
    """(body lines, sommaire lines). Drops page 1 (cover) and the running headers.

    A page that starts with "SOMMAIRE" / "فهرس" is sommaire up to its last entry (a line
    ending in dot leaders and a page number); what follows on that page is body, since the
    first text often starts on the sommaire's last page.
    """
    body: list[Line] = []
    sommaire: list[Line] = []
    for number, page in enumerate(pages, 1):
        if number == 1:
            continue  # the cover: subscription prices, the start of the sommaire
        paragraphs = page.split("\n\n")
        head = paragraphs[0].split("\n") if paragraphs else []
        if (
            head
            and len(head) <= MAX_HEADER_LINES
            and _RUNNING_HEADER.search(fold(paragraphs[0], language))
        ):
            paragraphs = paragraphs[1:]
        lines = [
            Line(number, clean(t, language).strip()) for t in "\n\n".join(paragraphs).split("\n")
        ]
        first = next((ln.text for ln in lines if ln.text), "")
        if _SOMMAIRE.match(fold(first, language)):
            last = _sommaire_cutoff(lines, language)
            sommaire.extend(lines[: last + 1])
            lines = lines[last + 1 :]
        body.extend(lines)
        body.append(Line(number, ""))  # a page end is a paragraph end
    return body, sommaire


# --- lines → texts ----------------------------------------------------------------------------


def _heading_match(text: str, language: str) -> str | None:
    """The text_type if ``text`` starts a text heading, else None."""
    folded = fold(text, language)
    if not folded:
        return None
    if language == "fr":
        if not folded[0].isupper():
            return None  # real headings start capitalized; lowercase "décret" is mid-sentence
        if _FR_RECTIFICATIF.match(folded):
            return "rectificatif"
        m = _FR_HEADING.match(folded)
        if not m:
            return None
        kind_str = m.group("type")
        # Reject blank form templates ("Arrêté du portant...") and section headings
        # ("Règlement des différends").
        after = m.group("after")
        if after.lower() in ("portant", "relatif", "relative", "fixant", "modifiant", "completant"):
            return None
        if kind_str.lower().startswith("règlement") or kind_str.lower().startswith("reglement"):
            if not m.group("numblock") and not re.match(r"^(?:\d|1er\b)", after, re.IGNORECASE):
                return None
        for pattern, text_type in _FR_TYPES:
            if re.fullmatch(pattern, kind_str, re.IGNORECASE):
                return text_type
        return None
    if _AR_RECTIFICATIF.match(folded):
        return "rectificatif"
    m = _AR_HEADING.match(folded)
    types = _AR_TYPES
    if not m:
        m = _AR_HEADING_TIGHT.match(folded.replace(" ", ""))
        types = [(p.replace(" ", ""), t) for p, t in _AR_TYPES]
    if not m:
        return None
    for pattern, text_type in types:
        if re.fullmatch(pattern, m.group(1)):
            return text_type
    return None


def _constitution_start(lines: list[Line], i: int, language: str) -> bool:
    """Detect standalone CONSTITUTION / دستور heading (e.g. JO 2020 n° 82)."""
    folded = fold(lines[i].text, language)
    pat = _FR_CONSTITUTION if language == "fr" else _AR_CONSTITUTION
    if not pat.match(folded):
        return False
    sub = _FR_CONSTITUTION_SUB if language == "fr" else _AR_CONSTITUTION_SUB
    lookahead = " ".join(fold(ln.text, language) for ln in lines[i + 1 : i + 5] if ln.text)
    return bool(sub.search(lookahead))


def _is_separator(text: str) -> bool:
    return bool(text) and bool(_SEPARATOR.match(text))


def _is_banner(text: str, language: str) -> bool:
    if language == "fr":
        return len(text) >= 4 and bool(_FR_BANNER.match(text)) and any(c.isalpha() for c in text)
    return len(text) < 90 and bool(_AR_BANNER.match(fold(text, language)))


def _starts_paragraph(lines: list[Line], i: int, language: str) -> bool:
    if i == 0:
        return True
    prev = lines[i - 1].text
    return not prev or _is_separator(prev) or _is_banner(prev, language)


def _heading_end(lines: list[Line], start: int, language: str) -> int:
    """Index after the heading's last line: a separator, a blank line or the preamble starts."""
    stops_fr = re.compile(r"^(Le |La |Les |Vu |Sur |Par |Après |Considérant|Article|Art\.)")
    stops_ar = re.compile(r"^(ان |ان،|بناء|– |- |بموجب|بمقتضى|المادة)")
    end = start + 1
    while end < len(lines) and end - start < MAX_HEADING_LINES:
        text = lines[end].text
        folded = fold(text, language)
        if not text or _is_separator(text):
            break
        if (stops_fr if language == "fr" else stops_ar).match(folded):
            break
        end += 1
    return end


def _number(heading: str, language: str) -> str | None:
    """Extract the text's own YY-NNN number from the heading prefix only.

    Restricting to the prefix before ``du``/``des`` or ``مؤرخ`` ensures an unnumbered text
    (e.g. ``Arrêté du ... fixant les modalités d'application du décret exécutif n° 20-211``)
    never steals the referenced decree's number.
    """
    folded = fold(heading, language)
    if language == "fr":
        m = _FR_OWN_NUM_PREFIX.match(folded)
    else:
        m = _AR_OWN_NUM_PREFIX.match(folded) or _AR_OWN_NUM_TIGHT.match(folded.replace(" ", ""))
    if not m:
        return None
    year, num = m.group(1), m.group(2)
    # PRD §7: a text in the 2020-2026 window is numbered 19-NNN … 26-NNN. Arabic issues can
    # print the two numbers in the other order; swap when only the swap fits.
    if not 19 <= int(year) <= 26 and 19 <= int(num) <= 26 and len(num) == 2:
        year, num = num, year
    if len(year) != 2:
        return None
    return f"{year}-{int(num):02d}"


def _text_date(heading: str, language: str) -> date | None:
    """The heading's Gregorian date; Arabic bold headings may be letter-spaced ("جا نفي")."""
    found = first_date(heading, language)
    if found is None and language == "ar":
        found = first_date(heading.replace(" ", ""), language)
    return found


def _amends(heading: str, language: str) -> list[str]:
    folded = fold(heading, language)
    keys = []
    if language == "fr":
        for kind, year, num in _FR_AMENDS.findall(folded):
            text_type = _FR_AMENDED_TYPES.get(_plain(kind))
            if text_type:
                keys.append(f"{TYPE_CODES[text_type]}-{year}-{int(num):02d}")
    else:
        for kind, year, num in _AR_AMENDS.findall(folded):
            text_type = _AR_AMENDED_TYPES.get(kind)
            if text_type and len(year) == 2:
                keys.append(f"{TYPE_CODES[text_type]}-{year}-{int(num):02d}")
    return list(dict.fromkeys(keys))


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def split_texts(lines: list[Line], language: str) -> list[Text]:
    """Cut the issue's body lines into texts at their headings."""
    starts: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        if not line.text:
            continue
        if _constitution_start(lines, i, language):
            starts.append((i, "autre"))
            continue
        if not _starts_paragraph(lines, i, language):
            continue
        text_type = _heading_match(line.text, language)
        if not text_type and i + 1 < len(lines) and lines[i + 1].text:
            # Handle headings whose "du" / "مؤرخ" wrapped onto the second line.
            text_type = _heading_match(f"{line.text} {lines[i + 1].text}", language)
        if text_type:
            starts.append((i, text_type))
    texts: list[Text] = []
    # Preserve substantial content before the first recognized heading instead of dropping it.
    first_start = starts[0][0] if starts else len(lines)
    leading = [
        ln
        for ln in lines[:first_start]
        if ln.text
        and not _is_separator(ln.text)
        and not _is_banner(ln.text, language)
        and not _SOMMAIRE_ENTRY.search(ln.text)
    ]
    if len(leading) >= 5 and sum(len(ln.text) for ln in leading) >= 200:
        lead_pieces = split_pieces(lines[:first_start], language)
        if lead_pieces:
            texts.append(
                Text(
                    heading=[leading[0]],
                    text_type="autre",
                    number=None,
                    text_date=_text_date(" ".join(ln.text for ln in leading[:4]), language),
                    amends=[],
                    banner="",
                    pieces=lead_pieces,
                )
            )
    for k, (start, text_type) in enumerate(starts):
        stop = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        head_end = _heading_end(lines, start, language)
        heading = lines[start:head_end]
        title = " ".join(ln.text for ln in heading)
        banner = ""
        for j in range(start - 1, max(-1, start - 4), -1):
            if lines[j].text and _is_banner(lines[j].text, language):
                banner = lines[j].text
                break
        text_date = _text_date(title, language)
        if text_date is None and texts and _constitution_start(lines, start, language):
            # Inherit promulgation date so FR and AR Constitution get the same text_key.
            text_date = texts[-1].text_date
        text = Text(
            heading=heading,
            text_type=text_type,
            number=_number(title, language),
            text_date=text_date,
            amends=_amends(title, language),
            banner=banner,
        )
        text.pieces = split_pieces(lines[head_end:stop], language)
        if text.pieces:  # a heading with nothing under it is a sommaire entry that leaked
            texts.append(text)
    return texts


# --- a text → pieces --------------------------------------------------------------------------


def _article_heading(text: str, language: str) -> re.Match | None:
    if _SOMMAIRE_ENTRY.search(text):
        return None  # TOC entries inside a cahier des charges are not real articles
    return (_FR_ARTICLE if language == "fr" else _AR_ARTICLE).match(fold(text, language))


def _article_number(m: re.Match, language: str) -> str:
    num = m.group("num").replace(" ", "").lower()
    base = "1" if num in ("1er", "unique", "الاولى", "الوحيدة") else str(int(num))
    suffix = m.group("suffix")
    if not suffix:
        return base
    if language == "fr":
        return f"{base} {suffix.lower()}"
    return f"{base} {_AR_SUFFIXES.get(m.group('rank'), 'bis')}"


def _base(article: str) -> int:
    return int(article.split()[0])


def _section(text: str, language: str) -> tuple[int, str] | None:
    if len(text) > 80:
        return None
    if language == "fr":
        m = _FR_SECTION.match(text)
        if m:
            return _FR_SECTION_LEVEL[m.group(1).lower()], text
        return None
    m = _AR_SECTION.match(fold(text, language))
    if m:
        return _AR_SECTION_LEVEL[m.group(1)], text
    return None


def _closes_quote(text: str) -> bool:
    s = text.rstrip()
    if not s:
        return False
    if s.endswith(("»", "».", "» .", "»;", "»,", "”.", "”", "”؛", "”،")):
        return True
    if s.endswith(('".', '"', '";', '",', '"،')) and s.count('"') % 2 == 1:
        return True
    return False


def split_pieces(lines: list[Line], language: str) -> list[Piece]:
    """Preamble, articles (quoted articles kept inside), annexes; short signatures dropped."""
    enact = _FR_ENACT if language == "fr" else _AR_ENACT
    signature = _FR_SIGNATURE if language == "fr" else _AR_SIGNATURE
    annex = _FR_ANNEX if language == "fr" else _AR_ANNEX
    post_sig_resume = _FR_POST_SIG_RESUME if language == "fr" else _AR_POST_SIG_RESUME
    has_articles = any(_article_heading(ln.text, language) for ln in lines if ln.text)

    pieces: list[Piece] = []
    current = Piece("pre" if has_articles else "body", [])
    sections: dict[int, str] = {}
    pending_section: tuple[int, str] | None = None
    after_signature = False
    sig_lines_seen = 0
    in_quote = False
    last_article: str | None = None

    def push(piece: Piece) -> None:
        if any(ln.text for ln in piece.lines):
            pieces.append(piece)

    def start_annex(line: Line) -> Piece:
        return Piece("annex", [line], index=sum(p.kind == "annex" for p in pieces) + 1)

    prev_blank = True
    for line in lines:
        text = line.text
        folded = fold(text, language)
        standalone = prev_blank
        prev_blank = not text
        if _is_separator(text):
            prev_blank = True
            continue
        if (
            text
            and annex.match(folded)
            and (
                after_signature
                or (current.kind in ("article", "annex") and standalone and len(text) <= 60)
            )
        ):
            push(current)
            current = start_annex(line)
            after_signature = False
            sig_lines_seen = 0
            in_quote = False
            continue
        if text and signature.match(folded) and not in_quote and current.kind != "annex":
            push(current)
            current = Piece("signature", [])
            after_signature = True
            sig_lines_seen = 0
            in_quote = False
            continue
        if after_signature:
            if not text:
                continue
            # Never silently discard substantial post-signature content (conventions, charters,
            # schedules, or a missed next text). Only short signatory lines are dropped.
            if (
                post_sig_resume.match(folded)
                or _article_heading(text, language) is not None
                or len(text) > MAX_SIGNATURE_LINE_LEN
                or sig_lines_seen >= MAX_SIGNATURE_LINES
            ):
                after_signature = False
                sig_lines_seen = 0
                current = start_annex(line)
            else:
                sig_lines_seen += 1
            continue
        if current.kind == "pre" and enact.search(folded):
            current.lines.append(line)
            push(current)
            current = Piece("between", [])
            continue
        if text and pending_section is not None and not _article_heading(text, language):
            level, title = pending_section
            pending_section = None
            if len(text) <= 80 and not _section(text, language):
                sections[level] = f"{title} — {text}"
                continue
        if text and (sec := _section(text, language)) and current.kind in ("article", "between"):
            level, title = sec
            sections = {k: v for k, v in sections.items() if k < level}
            sections[level] = title
            pending_section = sec
            continue
        m = _article_heading(text, language) if text else None
        if m and current.kind in ("pre", "between", "article", "body"):
            number = _article_number(m, language)
            if _is_quoted(m, number, last_article, current, in_quote):
                current.lines.append(line)
                in_quote = not _closes_quote(text)
                continue
            in_quote = False
            pending_section = None
            if current.kind != "between":
                push(current)
            current = Piece(
                "article",
                [line],
                article=number,
                label=_label(m.group("label"), language),
                section_path=tuple(sections[k] for k in sorted(sections)),
            )
            last_article = number
            continue
        if (
            text
            and standalone
            and current.kind in ("between", "pre", "body")
            and not annex.match(folded)
            and _section(text, language) is None
            and _is_banner(text, language)
        ):
            continue  # a ministry or section banner between texts
        if current.kind == "between":
            if text:
                current = Piece("body", [line])  # text after the enacting line, no article yet
            continue
        current.lines.append(line)
        if in_quote and text and _closes_quote(text):
            in_quote = False
    if current.kind not in ("signature", "between"):
        push(current)
    return pieces


def _is_quoted(
    m: re.Match, number: str, last: str | None, current: Piece, in_quote: bool = False
) -> bool:
    """A heading inside an amending article: quoted, inside an open quote, or after a colon."""
    if m.group("quote"):
        return True
    if last is None or current.kind != "article":
        return False
    if in_quote:
        # Stay inside the amending article for multi-article insertions (e.g. 403 ter..duodecies)
        # until the outer text's next sequential article resumes.
        return _base(number) != _base(last) + 1
    expected = {_base(last), _base(last) + 1}
    if _base(number) in expected:
        return False
    previous = next((ln.text for ln in reversed(current.lines) if ln.text), "")
    return previous.rstrip().endswith(":")


def _label(label: str, language: str) -> str:
    label = re.sub(r"\s+", " ", label).strip()
    if language == "ar":
        label = re.sub(r"^ا ?ل ?م ?ا ?د ?ة", "المادة", label)
        label = label.replace("ا ل ا و ل ى", "الاولى").replace("الاولى", "الأولى")
        return label.replace("ا ل و ح ي د ة", "الوحيدة")
    return label


# --- issue -------------------------------------------------------------------------------------


def chunk_issue(pages: list[str], language: str) -> Issue:
    body, sommaire = page_lines(pages, language)
    return Issue(split_texts(body, language), sommaire)


def text_keys(texts: list[Text], language: str) -> list[tuple[str, int | None]]:
    """(text_key, duplicate) per text; unnumbered texts get {code}-{YYYYMMDD}-{n}.

    n counts unnumbered texts of the same type and date in the issue, in order, so the
    French and Arabic editions (same order) give the same keys.
    """
    out: list[tuple[str, int | None]] = []
    seen: Counter[str] = Counter()
    unnumbered: Counter[str] = Counter()
    for t in texts:
        code = TYPE_CODES[t.text_type]
        if t.number:
            key = f"{code}-{t.number}"
        else:
            stamp = t.text_date.strftime("%Y%m%d") if t.text_date else "00000000"
            unnumbered[f"{code}-{stamp}"] += 1
            key = f"{code}-{stamp}-{unnumbered[f'{code}-{stamp}']}"
        seen[key] += 1
        out.append((key, seen[key] if seen[key] > 1 else None))
    return out


# "autre" texts named by their heading's first word, so a Bank of Algeria règlement reads
# "Règlement n° 20-01" / "النظام رقم 20-01" rather than "Texte n° 20-01". Folded Arabic.
_FR_OTHER_NAMES = [
    (r"R[èe]glement", "Règlement"),
    (r"Instruction", "Instruction"),
    (r"Circulaire", "Circulaire"),
    (r"D[ée]lib[ée]ration", "Délibération"),
    (r"Proclamation", "Proclamation"),
    (r"CONSTITUTION|Constitution", "Constitution"),
]
_AR_OTHER_NAMES = [
    (r"نظم داخليه|نظام داخلي", "النظام الداخلي"),
    (r"نظام|نظم", "النظام"),
    (r"تعليمه", "التعليمة"),
    (r"منشور", "المنشور"),
    (r"مداوله", "المداولة"),
    (r"اعلان", "الإعلان"),
    (r"دستور", "الدستور"),
]


def _other_label(title: str | None, language: str) -> str | None:
    """The name of an "autre" text from its heading's first word, or None."""
    if not title:
        return None
    head = fold(title, language).replace("ة", "ه").strip() if language == "ar" else title.strip()
    for pattern, label in _FR_OTHER_NAMES if language == "fr" else _AR_OTHER_NAMES:
        if re.match(pattern, head):
            return label
    return None


def citation_text(t: Text, language: str) -> str:
    """citations[].text: "Décret exécutif n° 19-379" / "المرسوم التنفيذي رقم 19-379".

    ``t`` needs ``text_type``, ``number`` and ``text_date``; an "autre" text is named from its
    ``title`` when it has one (Règlement, Instruction, الدستور, …).
    """
    other = _other_label(getattr(t, "title", None), language) if t.text_type == "autre" else None
    if other == "Constitution" or other == "الدستور":
        return other
    if language == "fr":
        label = other or FR_LABELS[t.text_type]
        if t.number:
            return f"{label} n° {t.number}"
        if t.text_date:
            d = t.text_date
            day = "1er" if d.day == 1 else str(d.day)
            return f"{label} du {day} {_FR_MONTH_NAMES[d.month - 1]} {d.year}"
        return label
    label = other or AR_LABELS[t.text_type]
    if t.number:
        return f"{label} رقم {t.number}"
    if t.text_date:
        d = t.text_date
        dated = "المؤرخة" if label.endswith("ة") else "المؤرخ"  # التعليمة/المداولة: feminine
        return f"{label} {dated} في {d.day} {_AR_MONTH_NAMES[d.month - 1]} {d.year}"
    return label


def piece_key(piece: Piece) -> str:
    if piece.kind == "article":
        return article_key(piece.article)
    if piece.kind == "annex":
        return f"annex{piece.index}"
    if piece.kind == "body":
        return "body"
    return "pre"


def piece_text(piece: Piece) -> str:
    return lines_text(piece.lines)


def lines_text(lines: list[Line]) -> str:
    text = "\n".join(ln.text for ln in lines)
    text = re.sub(r"\n{2,}", "\n", text).strip()
    return rejoin_hyphens(text)


# --- sommaire cross-check (PRD FR-2) ----------------------------------------------------------

_SOMMAIRE_PAGE = re.compile(r"\.{4,}\s*(\d{1,3})\s*$")


def sommaire_pages(sommaire: list[Line]) -> list[int]:
    """Target page numbers listed in the issue's sommaire entries."""
    return [int(m.group(1)) for ln in sommaire if (m := _SOMMAIRE_PAGE.search(ln.text))]


def sommaire_match(sommaire: list[Line], texts: list[Text], tolerance: int = 1) -> tuple[int, int]:
    """(matched, total) sommaire entries whose page matches a text start within ±tolerance."""
    targets = sommaire_pages(sommaire)
    if not targets:
        return 0, 0
    text_pages = [t.heading[0].page for t in texts if t.heading]
    matched = sum(1 for pg in targets if any(abs(tp - pg) <= tolerance for tp in text_pages))
    return matched, len(targets)


def split_lines(lines: list[Line], count, max_tokens: int = MAX_PART_TOKENS) -> list[list[Line]]:
    """Split a piece into parts of at most ``max_tokens`` along printed lines.

    ``count`` is a token counter (text -> int). Lines keep their page, so every part knows its
    pages. Lines are only cut when one line alone is over budget (at sentence ends, then
    words). Concatenating the parts gives back every line, in order.
    """
    lines = [ln for ln in lines if ln.text]
    if count(lines_text(lines)) <= max_tokens:
        return [lines]
    units: list[Line] = []
    for ln in lines:
        if count(ln.text) <= max_tokens:
            units.append(ln)
            continue
        for sentence in re.split(r"(?<=[.;:!?؛])\s+", ln.text):
            if count(sentence) <= max_tokens:
                units.append(Line(ln.page, sentence))
                continue
            buf: list[str] = []
            for word in sentence.split(" "):
                if buf and count(" ".join([*buf, word])) > max_tokens:
                    units.append(Line(ln.page, " ".join(buf)))
                    buf = []
                buf.append(word)
            if buf:
                units.append(Line(ln.page, " ".join(buf)))
    parts: list[list[Line]] = []
    current: list[Line] = []
    for unit in units:
        if current and count(lines_text([*current, unit])) > max_tokens:
            parts.append(current)
            current = []
        current.append(unit)
    if current:
        parts.append(current)
    return parts

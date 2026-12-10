"""Gregorian dates as the Journal Officiel prints them, in French and Arabic.

"correspondant au 5 janvier 2020" / "الموافق 5 جانفي سنة 2020". Used for issue dates (front
page) and text dates (signature date in a text's heading). Arabic issues use both the Algerian
month names (جانفي, جويلية, أوت) and the Middle-Eastern ones (يناير, يوليو, غشت/أغسطس).
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date

FR_MONTHS = {
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
}  # fmt: skip
AR_MONTHS = {
    "جانفي": 1, "يناير": 1, "فيفري": 2, "فبراير": 2, "مارس": 3, "افريل": 4, "ابريل": 4,
    "ماي": 5, "مايو": 5, "جوان": 6, "يونيو": 6, "جويلية": 7, "يوليو": 7, "اوت": 8,
    "اغسطس": 8, "غشت": 8, "سبتمبر": 9, "اكتوبر": 10, "نوفمبر": 11, "ديسمبر": 12,
}  # fmt: skip

FR_DATE = re.compile(
    r"correspondant\s+au\s+(\d{1,2}|1er)\s*(?:er)?\s+([a-z]+)\s+(\d{4})", re.IGNORECASE
)
# "<day> <month> سنة|عام <year>"; spaces are optional, some pages lose them ("سبتمبرسنة").
# The Hijri date next to it uses Hijri month names, so it never matches.
AR_DATE = re.compile(r"(\d{1,2}|اول)\s*(" + "|".join(AR_MONTHS) + r")\s*(?:سنة|عام)\s*(\d{4})")

_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_BIDI_AND_TATWEEL = re.compile("[‎‏‪-‮⁦-⁩ـ]")
_ARABIC_MARKS = re.compile("[ً-ٰٟ]")  # harakat, shadda, superscript alef
_ALEF = str.maketrans("أإآٱ", "اااا")


def fold_fr(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


def fold_ar(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_ARABIC_INDIC)
    text = _BIDI_AND_TATWEEL.sub("", text)
    text = _ARABIC_MARKS.sub("", text)
    return text.translate(_ALEF)


def make_date(year: str, month: int, day: str) -> date | None:
    try:
        return date(int(year), month, 1 if day in ("1er", "اول") else int(day))
    except ValueError:
        return None


def first_date(text: str, language: str) -> date | None:
    """The first Gregorian date in ``text`` (already in reading order), or None."""
    if language == "fr":
        for m in FR_DATE.finditer(fold_fr(text)):
            if (month := FR_MONTHS.get(m[2])) and (d := make_date(m[3], month, m[1])):
                return d
        return None
    for m in AR_DATE.finditer(fold_ar(text)):
        if d := make_date(m[3], AR_MONTHS[m[2]], m[1]):
            return d
    return None

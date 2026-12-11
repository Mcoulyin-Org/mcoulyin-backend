"""Layout-aware page text for Journal Officiel PDFs, built from PDFium's per-glyph boxes.

Library readers return the gazette's Arabic text with columns run together, words broken around
kashida (``ب ـــ ع ـــ ن``) and fragments moved within a line, and they disagree on direction
between the two typesetting chains (see ``gazette_text``). This reader ignores the order in
which glyphs are stored and rebuilds the reading order from where they sit on the page:

1. glyphs → units: characters sharing one box are one glyph (a ligature such as لم or لأ);
2. units → lines: clustered by vertical centre;
3. the column gutter is the emptiest vertical band near the middle of the page; a line with a
   unit across it is full width (titles, tables), otherwise it splits into a right and a left
   part;
4. reading order: top to bottom in bands between full-width lines; inside a band, the first
   column (right for Arabic, left for French) and then the other;
5. inside a line, units are ordered by x (descending for Arabic) and a space goes wherever the
   gap between two glyphs is wider than a fraction of the line's glyph height. Kashida (tatweel)
   glyphs touch their neighbours, so stretched words stay whole; tatweel is then dropped;
6. in Arabic lines, runs of digits and Latin letters (with decimal and date separators between
   them, as in ``1090,00``) are put back in left-to-right order; dashes separate runs, so
   ``رقم 08-416`` keeps its numbers in the order the gazette means.

The output keeps one text line per printed line and a blank line where the vertical gap shows a
paragraph break, so the chunker sees the page as printed.
"""

from __future__ import annotations

import ctypes
import math
import re
import statistics
import unicodedata
from bisect import insort
from dataclasses import dataclass
from functools import lru_cache

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

# Word spaces come from the PDF's own space characters. Only a gap wider than this share of the
# line's median glyph height adds a space where the PDF has none (columns of a table, a
# number glued to a word by the typesetter).
SPACE_GAP = 0.75
# Measured gaps (in glyph heights) on 2021, 2023 and 2026 issues: inside words 0.1-0.3, word
# spaces 0.4 and up. French words always end in a gap ≥ 0.4; in Arabic that holds after a
# connecting letter (see _CONNECTING).
# The limits below are excess over the line's usual gap (≈ 0.15 h on an unspaced line).
LTR_SPACE_GAP = 0.3
CONNECTED_GAP = 0.25
# Gaps this wide (excess over usual, in glyph heights) always split words/table cells, even
# when a line has few PDF space glyphs.
WIDE_GAP_LTR = 0.55
WIDE_GAP_RTL = 1.6
# Minimum usual inter-glyph gap (in glyph heights) for a line to count as letter-spaced.
LETTER_SPACED_USUAL = 0.12
# Between a number and an Arabic word the typesetter often leaves a gap without a space glyph.
SCRIPT_GAP = 0.05
# A letter starts a new line unless it overlaps a line's core band by this share of the smaller
# height; marks and short glyphs then join the nearest band they touch within LINE_REACH.
LINE_OVERLAP = 0.1
LINE_REACH = 0.45
# Glyphs shorter than this share of the page's median glyph height are marks (dots, commas,
# shadda): they never start a line.
MARK_HEIGHT = 0.5
# Running header: in the top 12% of the page, above a gap of at least 12 pt; its blocks (title,
# date stack, page number) are split at horizontal gaps wider than 3 glyph heights.
HEADER_ZONE = 0.12
HEADER_LOOKAHEAD = 0.24
HEADER_GAP = 12.0
HEADER_BLOCK_GAP = 3.0
# A vertical gap larger than this many median line pitches starts a new paragraph.
PARAGRAPH_GAP = 1.6
# The gutter is looked for in the middle band of the page.
GUTTER_SEARCH = (0.35, 0.65)
# Maximum share of lines in a zone that may cross a genuine two-column gutter.
GUTTER_MAX_CROSS = 0.30
# Minimum share of lines that must respect the gutter (left-only, right-only or ≥6 pt gap).
GUTTER_MIN_RESPECT = 0.65
GUTTER_MIN_GAP = 6.0
# Minimum alphabetic share on each side of a gutter (guards against splitting numeric tables).
GUTTER_MIN_ALPHA = 0.45
# A short zone (<4 lines) only splits on a clear, centered, zero-crossing gutter.
SMALL_ZONE_LINES = 4
SMALL_ZONE_GUTTER_WIDTH = 10.0
# A line crossing the gutter with fewer glyphs than this is a column line that overhangs.
MIN_CROSSING = 3
# Fewer rotated glyphs than this on a page are noise, not a sideways table.
MIN_ROTATED = 20
# A page-wide empty band this tall (pt) separates two stacks of columns. Measured: gaps between
# texts 26-27 pt, ordinary line and paragraph gaps at most 11 pt.
BAND_GAP = 18.0
# A zone without a gutter is retried at smaller page-wide gaps: a two-column text can end right
# above a full-width annex table (measured 11.6-12.1 pt between them), whose rows cross the
# gutter. A cut is kept only if a side of at least SPLIT_MIN_LINES lines then has a gutter across
# the page centre: a budget table's header and first rows have a gap at their amounts column
# (measured x 343-386 on a 595 pt page), the columns' gutter is at x 285-309.
SPLIT_GAP = 8.0
SPLIT_MIN_LINES = 8

_LTR_CHAR = re.compile(r"[0-9A-Za-z٠-٩۰-۹À-ɏ]")
# Separators that stay inside a left-to-right run when they sit between two LTR characters
# (decimals, phone numbers, dates). Dashes are not among them: in "رقم 08-416" the two numbers
# are separate runs laid out right to left. Measured on 35 issue pairs against the French twin
# ("n° 08-416"): with dashes as separators 3,330 of 3,394 text numbers match, as joiners 36 do.
_LTR_JOINERS = set(".,/:%")
_TATWEEL = "ـ"
# Letters that connect to the next letter inside a word. Followed by a visible gap, such a
# letter is in its final form, so the gap is a word space even without a space glyph. After the
# other letters (ا د ذ ر ز و ة) gaps are normal inside words. Brackets need no mirroring: the
# PDFs store the codepoint of the glyph drawn at each position (checked on both chains).
_CONNECTING = set("بتثجحخسشصضطظعغفقكلمنهيئ")
# Letters that only ever end a word: any gap after them is a word space.
_FINAL_ONLY = set("ةى")


@dataclass
class Unit:
    text: str
    left: float
    right: float
    bottom: float
    top: float
    id: int = 0
    angle: int = 0  # 0, 90, 180 or 270: the glyph's rotation on the page

    @property
    def height(self) -> float:
        return self.top - self.bottom


@dataclass
class Glyphs:
    units: list[Unit]
    # Pairs of unit ids that are neighbours in the content stream with a real space between them.
    # The stream order differs between the typesetting chains, but a space between two glyphs
    # means a word boundary between them either way.
    spaced: set[tuple[int, int]]


def _char_codes(handle, count: int) -> list[int]:
    """Every character code of the page in one PDFium call (one call per glyph is slow).

    The bulk call returns UTF-16; if the page has characters outside the BMP (surrogate pairs),
    indices would shift, so fall back to asking per character.
    """
    buf = (ctypes.c_ushort * (count + 1))()
    pdfium_c.FPDFText_GetText(handle, 0, count, buf)
    codes = list(buf[:count])
    if any(0xD800 <= c <= 0xDFFF for c in codes):
        return [pdfium_c.FPDFText_GetUnicode(handle, i) for i in range(count)]
    # The bulk call reports some control characters (PDFium's 0x02 line-end hyphen marker)
    # as U+FFFE; ask those few one by one so the result matches the per-character call.
    for i, c in enumerate(codes):
        if c == 0xFFFE:
            codes[i] = pdfium_c.FPDFText_GetUnicode(handle, i)
    return codes


def _units(textpage: pdfium.PdfTextPage) -> Glyphs:
    handle = textpage.raw
    count = pdfium_c.FPDFText_CountChars(handle)
    left, right, bottom, top = (ctypes.c_double() for _ in range(4))
    units: list[Unit] = []
    spaced: set[tuple[int, int]] = set()
    last_box = None
    space_since_last = False
    codes = _char_codes(handle, count)
    for i in range(count):
        code = codes[i]
        ch = chr(code) if code else ""
        if not ch or ch in "\ufffe\ufeff\u200e\u200f\r\n":
            continue
        if 0xE800 <= code <= 0xE8FF:
            # Font-specific Arabic diacritic PUA glyphs: dropping them avoids floating
            # single-glyph lines and preserves real word gaps between neighbours.
            continue
        if 0xF000 <= code <= 0xF0FF:
            ch = "•"
        if ch.isspace():
            if not pdfium_c.FPDFText_IsGenerated(handle, i):
                space_since_last = True
            last_box = None
            continue
        if pdfium_c.FPDFText_IsGenerated(handle, i):
            continue
        pdfium_c.FPDFText_GetCharBox(handle, i, left, right, bottom, top)
        box = (left.value, right.value, bottom.value, top.value)
        if box == last_box and units:
            units[-1].text += ch  # another character of the same glyph (ligature)
            continue
        last_box = box
        if box[1] - box[0] <= 0 and box[3] - box[2] <= 0:
            continue  # zero-size glyph: invisible text
        angle = round(math.degrees(pdfium_c.FPDFText_GetCharAngle(handle, i)) / 90) % 4 * 90
        unit = Unit(ch, *box, id=len(units), angle=angle)
        if space_since_last and units:
            spaced.add((units[-1].id, unit.id))
            spaced.add((unit.id, units[-1].id))
        space_since_last = False
        units.append(unit)
    return Glyphs(units, spaced)


def _overlap(u: Unit, bottom: float, top: float) -> float:
    return min(u.top, top) - max(u.bottom, bottom)


def _line_for(u: Unit, bands: list[tuple[float, float]], start: int) -> int | None:
    """The line ``u`` belongs to: its core band, widened for marks and descenders, must meet
    the unit; among those, the most overlap with the plain band wins."""
    best, best_key = None, None
    for k in range(start, len(bands)):
        b, t = bands[k]
        reach = LINE_REACH * (t - b)
        if u.top < b - reach or u.bottom > t + reach:
            continue
        key = (_overlap(u, b, t), -abs((u.bottom + u.top) - (b + t)))
        if best_key is None or key > best_key:
            best, best_key = k, key
    return best


def _median_sorted(xs: list[float]) -> float:
    """``statistics.median`` of an already sorted list (same result, no sort)."""
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def _lines(units: list[Unit]) -> list[list[Unit]]:
    """Group units into printed lines.

    Glyph boxes vary a lot in height: letters hang below the line (ي ر و ج م), commas sit under
    it, dots and shadda above it. A line is its core band (median bottom and top of its glyphs);
    a glyph joins the nearest band it touches once the band is widened by ``LINE_REACH``.
    Tall glyphs go first so the bands are set by letters, not by marks.
    """
    if not units:
        return []
    lines: list[list[Unit]] = []
    bands: list[tuple[float, float]] = []
    letter_heights = [
        u.height for u in units if u.text != _TATWEEL and not _is_mark(u) and u.height > 0
    ]
    h = (
        statistics.median(letter_heights)
        if letter_heights
        else statistics.median(u.height for u in units)
    )
    core = [u for u in units if u.height >= MARK_HEIGHT * h]
    marks = [u for u in units if u.height < MARK_HEIGHT * h]
    # Sorted bottoms and tops per line, so a band's medians update without re-sorting.
    bottoms: list[list[float]] = []
    tops: list[list[float]] = []
    for u in sorted(core, key=lambda u: -u.top):
        k = _line_for(u, bands, max(0, len(bands) - 3))
        if k is not None and _overlap(u, *bands[k]) >= LINE_OVERLAP * min(
            u.height, bands[k][1] - bands[k][0]
        ):
            lines[k].append(u)
            insort(bottoms[k], u.bottom)
            insort(tops[k], u.top)
            bands[k] = (_median_sorted(bottoms[k]), _median_sorted(tops[k]))
        else:
            lines.append([u])
            bands.append((u.bottom, u.top))
            bottoms.append([u.bottom])
            tops.append([u.top])
    for u in marks:
        k = _line_for(u, bands, 0)
        if k is None:
            lines.append([u])
            bands.append((u.bottom, u.top))
        else:
            lines[k].append(u)
    return lines


def _alpha_share(units: list[Unit]) -> tuple[int, float]:
    al = dg = 0
    for u in units:
        for c in u.text:
            if c.isalpha():
                al += 1
            elif c.isdigit():
                dg += 1
    tot = al + dg
    return tot, (al / tot if tot else 1.0)


def _gutter(units: list[Unit], width: float) -> tuple[float, float] | None:
    """The emptiest vertical band in the middle of the page, if it is a prose column gutter.

    Uses per-line crossing counts instead of raw glyph density so a handful of full-width lines
    cannot hide a genuine two-column gutter, rejects single-column prose paragraphs that only
    share an accidental narrow space, and refuses to split numeric tables down the middle.
    """
    lines = _lines(units)
    n_lines = len(lines)
    if n_lines < 2:
        return None
    w_len = int(width) + 2
    lo, hi = int(width * GUTTER_SEARCH[0]), int(width * GUTTER_SEARCH[1])
    line_cover = [0] * w_len
    for ln in lines:
        xs: set[int] = set()
        for u in ln:
            if _is_mark(u):
                continue
            x0, x1 = max(0, int(u.left)), min(w_len - 1, int(u.right))
            xs.update(range(x0, x1 + 1))
        for x in xs:
            line_cover[x] += 1

    small_zone = n_lines < SMALL_ZONE_LINES
    limit = 0 if small_zone else int(GUTTER_MAX_CROSS * n_lines)
    min_width = SMALL_ZONE_GUTTER_WIDTH if small_zone else 4.0
    search_lo, search_hi = (int(width * 0.44), int(width * 0.56)) if small_zone else (lo, hi)
    if search_lo >= search_hi:
        return None
    min_cross = min(line_cover[search_lo:search_hi])
    if min_cross > limit:
        return None
    # Keep the gutter band tight around ``min_cross`` so short lines in a column never widen
    # the gutter and pull column lines into ``crossing``.
    band_limit = min_cross if small_zone else min(limit, min_cross + 1)

    # Pick the widest band in the search window with at most ``band_limit`` crossing lines;
    # prefer bands closer to the horizontal centre on ties.
    bands: list[tuple[int, int]] = []
    start = None
    for x in range(search_lo, search_hi + 1):
        if x < search_hi and line_cover[x] <= band_limit:
            start = x if start is None else start
        elif start is not None:
            if x - start >= min_width:
                bands.append((start, x))
            start = None
    if not bands:
        return None
    center = width / 2
    best = max(bands, key=lambda b: (b[1] - b[0], -abs((b[0] + b[1]) / 2 - center)))
    g0, g1 = float(best[0]), float(best[1])
    mid = (g0 + g1) / 2

    # Table guard: refuse to split when either side is predominantly numeric (budget/tariff tables).
    left_u = [u for u in units if (u.left + u.right) < 2 * mid]
    right_u = [u for u in units if (u.left + u.right) >= 2 * mid]
    if not left_u or not right_u:
        return None
    for side in (left_u, right_u):
        tot, share = _alpha_share(side)
        if tot >= 20 and share < GUTTER_MIN_ALPHA:
            return None

    # Separation check: genuine two-column prose has most lines either confined to one side or
    # cleanly split by a ≥GUTTER_MIN_GAP pt gap across ``mid``.
    if not small_zone:
        left_only = right_only = gap_lines = 0
        for ln in lines:
            base = [u for u in ln if not _is_mark(u)]
            if not base:
                continue
            ls = [u for u in base if (u.left + u.right) < 2 * mid]
            rs = [u for u in base if (u.left + u.right) >= 2 * mid]
            if not rs:
                left_only += 1
            elif not ls:
                right_only += 1
            else:
                gap = min(u.left for u in rs) - max(u.right for u in ls)
                if gap >= GUTTER_MIN_GAP:
                    gap_lines += 1
        respect = left_only + right_only + gap_lines
        if respect < GUTTER_MIN_RESPECT * n_lines:
            return None
        if gap_lines + min(left_only, right_only) < 2:
            return None
    return g0, g1


def _reorder_ltr_runs(units: list[Unit]) -> list[Unit]:
    """In an RTL-ordered line, put digit/Latin runs back in left-to-right order."""
    out: list[Unit] = []
    i = 0
    while i < len(units):
        if not _LTR_CHAR.match(units[i].text):
            out.append(units[i])
            i += 1
            continue
        j = i
        while j + 1 < len(units) and (
            _LTR_CHAR.match(units[j + 1].text)
            or (
                units[j + 1].text in _LTR_JOINERS
                and j + 2 < len(units)
                and _LTR_CHAR.match(units[j + 2].text)
            )
        ):
            j += 1
        out.extend(reversed(units[i : j + 1]))
        i = j + 1
    return out


def _lone_letter(word: list[Unit]) -> bool:
    letters = [u for u in word if not _is_mark(u)]
    return (
        len(letters) == 1
        and len(letters[0].text) == 1
        and (letters[0].text != "و" and _script(letters[0]) == "arabic")
    )


def _is_mark(u: Unit) -> bool:
    return _is_mark_text(u.text)


@lru_cache(maxsize=4096)
def _is_mark_text(text: str) -> bool:
    return all(unicodedata.category(c) == "Mn" for c in text)


def _word_gap_limit(prev: Unit, u: Unit, rtl: bool) -> float:
    """How far above the line's usual gap (in glyph heights) a gap must be to split words."""
    if not rtl:
        return LTR_SPACE_GAP
    if _script(u) == "other":
        return SPACE_GAP  # punctuation sits after its word; only a real space glyph splits
    if {_script(prev), _script(u)} == {"ltr", "arabic"}:
        return SCRIPT_GAP
    if prev.text[-1] in _CONNECTING or prev.text[-1] in _FINAL_ONLY:
        return CONNECTED_GAP  # this letter ends its word whenever a gap follows it
    return SPACE_GAP


def _attach_marks(base: list[Unit], marks: list[Unit]) -> list[Unit]:
    """Attach combining marks immediately after their horizontally nearest base glyph.

    In Unicode combining marks always follow their base character (both LTR and RTL). Sorting
    marks by midpoint alongside letters puts floating French accents to the left of their vowel
    (e.g. ``Fait̀ a`` instead of ``Fait à``).
    """
    if not marks or not base:
        return base + marks
    attached: list[list[Unit]] = [[] for _ in base]
    centers = [(u.left + u.right) / 2 for u in base]
    for m in marks:
        mc = (m.left + m.right) / 2
        best_i = min(
            range(len(base)),
            key=lambda i: (
                0 if base[i].left - 1.0 <= mc <= base[i].right + 1.0 else 1,
                abs(centers[i] - mc),
            ),
        )
        attached[best_i].append(m)
    out: list[Unit] = []
    for u, ms in zip(base, attached, strict=True):
        out.append(u)
        out.extend(ms)
    return out


def _line_text(units: list[Unit], rtl: bool, spaced: set[tuple[int, int]]) -> str:
    if not units:
        return ""
    marks = [u for u in units if _is_mark(u)]
    base = [u for u in units if not _is_mark(u)]
    if not base:
        return "".join(u.text for u in marks).strip()
    # Tatweel (kashida) boxes are ~0.9 pt tall; exclude them so stretched Arabic lines don't
    # collapse the line's glyph height and turn normal kerning into word spaces.
    letter_heights = [u.height for u in base if u.text != _TATWEEL and u.height > 0]
    h = (
        statistics.median(letter_heights)
        if letter_heights
        else (statistics.median(u.height for u in base) or 1.0)
    )
    ordered_base = sorted(base, key=lambda u: -(u.left + u.right) if rtl else (u.left + u.right))
    ordered = _attach_marks(ordered_base, marks)
    gaps = [
        max(0.0, (a.left - b.right) if rtl else (b.left - a.right))
        for a, b in zip(ordered_base, ordered_base[1:], strict=False)
    ]
    # Justified lines are sometimes letter-spaced: every gap grows. Gaps are judged against the
    # line's usual gap (most neighbours are inside a word), not against zero.
    usual = statistics.median(gaps) if gaps else 0.0
    wide_limit = WIDE_GAP_RTL if rtl else WIDE_GAP_LTR
    # Word boundaries: the PDF's own space glyphs, plus gaps wider than the limits. On a genuinely
    # letter-spaced line (elevated usual gap, gap splits outnumbering real spaces), trust the
    # spaces, script transitions and wide column/cell gaps.
    boundary: list[str | None] = []  # per unit: "space", "wide", "gap", "script" or None
    prev: Unit | None = None
    for u in ordered:
        if prev is None or _is_mark(u):
            boundary.append(None)
            prev = prev if _is_mark(u) else u
            continue
        gap = (prev.left - u.right if rtl else u.left - prev.right) - usual
        limit = _word_gap_limit(prev, u, rtl)
        if (prev.id, u.id) in spaced:
            boundary.append("space")
        elif gap > wide_limit * h:
            boundary.append("wide")
        elif gap > limit * h:
            boundary.append("script" if limit == SCRIPT_GAP else "gap")
        else:
            boundary.append(None)
        prev = u
    n_space, n_gap = boundary.count("space"), boundary.count("gap")
    letter_spaced = n_space > 0 and n_gap > n_space and (rtl or usual > LETTER_SPACED_USUAL * h)
    words: list[list[Unit]] = []
    for u, kind in zip(ordered, boundary, strict=True):
        split = kind in ("space", "script", "wide") or (kind == "gap" and not letter_spaced)
        if kind == "gap" and rtl and words and _lone_letter(words[-1]):
            split = False  # Arabic has no one-letter words but و: a gap can't end one
        if not words or (split and not _is_mark(u)):
            words.append([u])
        else:
            words[-1].append(u)
    if rtl:
        # Flip LTR runs inside words, then the order of adjacent words that are wholly LTR.
        words = _reorder_ltr_words([_reorder_ltr_runs(w) for w in words])
    text = " ".join("".join(u.text for u in w) for w in words)
    text = text.replace(_TATWEEL, "")
    return re.sub(r" {2,}", " ", text).strip()


_ARABIC_LETTER = re.compile(r"[\u0621-\u064a\u0671-\u06d3\ufb50-\ufdff\ufe70-\ufefc]")


def _script(u: Unit) -> str:
    return _script_of(u.text)


@lru_cache(maxsize=4096)
def _script_of(text: str) -> str:
    if _LTR_CHAR.match(text):
        return "ltr"
    return "arabic" if _ARABIC_LETTER.match(text) else "other"


def _is_ltr_word(word: list[Unit]) -> bool:
    text = "".join(u.text for u in word)
    if ".." in text:
        return False  # dot leaders ("2020......") belong to RTL flow, not an LTR phrase
    return bool(_LTR_CHAR.match(text[0])) and all(
        _LTR_CHAR.match(c) or c in _LTR_JOINERS for c in text
    )


def _reorder_ltr_words(words: list[list[Unit]]) -> list[list[Unit]]:
    """Consecutive LTR words ("Art 5", "1090,00 DA") keep their left-to-right order."""
    out: list[list[Unit]] = []
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and _is_ltr_word(words[j]):
            j += 1
        if j - i > 1:
            out.extend(reversed(words[i:j]))
            i = j
        else:
            out.append(words[i])
            i += 1
    return out


def _absorb(lines: list[list[Unit]], units: list[Unit]) -> list[Unit]:
    """Move units that sit on one of ``lines`` into it; return the rest."""
    bands = [
        (statistics.median(u.bottom for u in ln), statistics.median(u.top for u in ln))
        for ln in lines
    ]
    rest = []
    for u in units:
        for ln, (b, t) in zip(lines, bands, strict=True):
            if _overlap(u, b, t) >= LINE_OVERLAP * max(1e-6, min(u.height, t - b)):
                ln.append(u)
                break
        else:
            rest.append(u)
    return rest


def _orient_ligatures(units: list[Unit]) -> None:
    """Put the letters of Arabic ligature glyphs in reading order.

    A ligature glyph (لا, لم, لمخ) maps to several letters. The 2020-2024 files store them in
    reading order, the newer "SGG" files in visual order. Lam starts nearly every Arabic
    ligature, so the page votes: if more ligatures end with lam than start with it, they are
    stored reversed.
    """
    ligatures = [u for u in units if len(u.text) > 1 and _ARABIC_LETTER.match(u.text[0])]
    starts = sum(u.text[0] == "ل" for u in ligatures)
    ends = sum(u.text[-1] == "ل" for u in ligatures)
    if ends > starts:
        for u in ligatures:
            u.text = u.text[::-1]


def _split_header(units: list[Unit], height: float) -> tuple[list[Unit], list[Unit]]:
    """Cut the running header off at the empty band under it.

    The header is a large title beside a small two-line date stack; laid out as one band it
    merges the three lines into one. It sits in the top ``HEADER_ZONE`` of the page, above a
    vertical gap of at least ``HEADER_GAP`` points (looking down to ``HEADER_LOOKAHEAD`` so a
    body starting below 12% still exposes the gap under the header).
    """
    header_floor = height * (1 - HEADER_ZONE)
    zone = [u for u in units if u.bottom > height * (1 - HEADER_LOOKAHEAD)]
    if not zone:
        return [], units
    spans = sorted(((u.bottom, u.top) for u in zone), reverse=True)
    low = spans[0][0]
    for bottom, top in spans[1:]:
        if low >= header_floor and low - top >= HEADER_GAP:
            cut = (low + top) / 2
            header = [u for u in units if u.bottom >= cut]
            return header, [u for u in units if u.bottom < cut]
        low = min(low, bottom)
    return [], units


def _header_lines(units: list[Unit], rtl: bool, spaced: set[tuple[int, int]]) -> list[str]:
    """Header blocks side by side (split at wide gaps), each with its own lines."""
    if not units:
        return []
    letter_heights = [
        u.height for u in units if u.text != _TATWEEL and not _is_mark(u) and u.height > 0
    ]
    h = (
        statistics.median(letter_heights)
        if letter_heights
        else statistics.median(u.height for u in units)
    )
    ordered = sorted(units, key=lambda u: u.left)
    blocks: list[list[Unit]] = [[ordered[0]]]
    reach = ordered[0].right
    for u in ordered[1:]:
        if u.left - reach > HEADER_BLOCK_GAP * h:
            blocks.append([u])
        else:
            blocks[-1].append(u)
        reach = max(reach, u.right)
    if rtl:
        blocks.reverse()
    out = []
    for block in blocks:
        for line in sorted(_lines(block), key=lambda ln: -max(u.top for u in ln)):
            out.append(_line_text(line, rtl, spaced))
    return [t for t in out if t]


def _upright(units: list[Unit], angle: int, width: float, height: float) -> tuple[float, float]:
    """Rotate the boxes of glyphs drawn at ``angle`` into an upright frame, in place.

    Landscape tables are drawn sideways on portrait pages. In the upright frame text runs
    along +x with glyphs pointing up +y, so the same layout applies. Returns the frame's size.
    """
    for u in units:
        x0, x1, y0, y1 = u.left, u.right, u.bottom, u.top
        if angle == 270:  # PDFium angles run clockwise: 270 reads bottom to top
            u.left, u.right, u.bottom, u.top = y0, y1, width - x1, width - x0
        elif angle == 90:  # reads top to bottom
            u.left, u.right, u.bottom, u.top = height - y1, height - y0, x0, x1
        elif angle == 180:
            u.left, u.right, u.bottom, u.top = width - x1, width - x0, height - y1, height - y0
    return (height, width) if angle in (90, 270) else (width, height)


def page_text(page: pdfium.PdfPage, rtl: bool) -> str:
    width, height = page.get_size()
    textpage = page.get_textpage()
    try:
        glyphs = _units(textpage)
    finally:
        textpage.close()
    units, spaced = glyphs.units, glyphs.spaced
    if not units:
        return ""
    if rtl:
        _orient_ligatures(units)
    # Most pages are upright; sideways tables are laid out on their own, after the upright text.
    by_angle: dict[int, list[Unit]] = {}
    for u in units:
        by_angle.setdefault(u.angle, []).append(u)
    parts = []
    for angle in sorted(by_angle, key=lambda a: (a != 0, -len(by_angle[a]))):
        group = by_angle[angle]
        if len(group) < MIN_ROTATED and angle != 0:
            continue  # a stray rotated glyph (a rule, a mark) carries no text worth keeping
        w, h = _upright(group, angle, width, height)
        parts.append(_layout(group, spaced, rtl, w, h, header=angle == 0))
    return "\n\n".join(p for p in parts if p)


def _band_breaks(lines: list[list[Unit]], min_gap: float = BAND_GAP) -> list[float]:
    """Heights (descending) of page-wide empty bands at least ``min_gap`` tall.

    A text that ends mid-page fills both columns above a drawn rule (a graphic, not text) and
    the next text fills both columns below it. With no text line across the page to mark it,
    the empty band itself is the break: the right and left columns above it are read before
    anything below.
    """
    spans = sorted((min(u.bottom for u in ln), max(u.top for u in ln)) for ln in lines)
    merged: list[list[float]] = []
    for bottom, top in spans:
        if merged and bottom <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], top)
        else:
            merged.append([bottom, top])
    breaks = [
        (merged[i][1] + merged[i + 1][0]) / 2
        for i in range(len(merged) - 1)
        if merged[i + 1][0] - merged[i][1] >= min_gap
    ]
    return sorted(breaks, reverse=True)


def _zone_lines(
    units: list[Unit], spaced: set[tuple[int, int]], rtl: bool, width: float
) -> list[tuple[float, str]]:
    """(top, text) lines of one zone in reading order: full-width lines, then columns."""
    gutter = _gutter(units, width)
    if gutter is None:
        tagged = [("full", ln) for ln in _lines(units)]
    else:
        g0, g1 = gutter
        crossing = [u for u in units if u.left < g1 and u.right > g0]
        # A full-width line (title, table row) crosses the gutter with several glyphs; a lone
        # glyph poking into it is the end of a column line and goes back to its column.
        full = [ln for ln in _lines(crossing) if len(ln) >= MIN_CROSSING]
        in_full = {id(u) for ln in full for u in ln}
        rest = _absorb(full, [u for u in units if id(u) not in in_full])
        middle = (g0 + g1) / 2
        tagged = [("full", ln) for ln in full]
        tagged += [
            ("left", ln) for ln in _lines([u for u in rest if u.left + u.right < 2 * middle])
        ]
        tagged += [
            ("right", ln) for ln in _lines([u for u in rest if u.left + u.right >= 2 * middle])
        ]
    tagged.sort(key=lambda item: -max(u.top for u in item[1]))
    breaks = _band_breaks([line for _, line in tagged])

    first, second = ("right", "left") if rtl else ("left", "right")
    out_lines: list[tuple[float, str]] = []  # (top of line, text)
    band: dict[str, list[tuple[float, list[Unit]]]] = {"left": [], "right": []}

    def flush() -> None:
        for side in (first, second):
            for top, line in band[side]:
                out_lines.append((top, _line_text(line, rtl, spaced)))
            band[side].clear()

    for side, line in tagged:
        top = max(u.top for u in line)
        while breaks and top < breaks[0]:
            flush()  # a page-wide gap: the columns above it are finished
            breaks.pop(0)
        if side == "full":
            flush()
            out_lines.append((top, _line_text(line, rtl, spaced)))
        else:
            band[side].append((top, line))
    flush()
    return out_lines


def _split_zone(units: list[Unit], width: float) -> list[list[Unit]]:
    """``units`` as one zone, or cut (top to bottom) at the smaller gaps that free a gutter.

    Only zones with no gutter are retried, so a page laid out in columns today is unchanged.
    """
    if _gutter(units, width) is not None:
        return [units]
    centre = width / 2
    lines = [((min(u.bottom for u in ln) + max(u.top for u in ln)) / 2, ln) for ln in _lines(units)]
    for y in _band_breaks([ln for _, ln in lines], SPLIT_GAP):
        for above in (True, False):
            side = [ln for mid, ln in lines if (mid >= y) == above]
            # A gutter across the centre has at most GUTTER_MAX_CROSS of the lines crossing it:
            # checked here first, since most zones without a gutter are tables that fail it.
            crossing = sum(
                1 for ln in side if any(u.left <= centre <= u.right and not _is_mark(u) for u in ln)
            )
            if len(side) < SPLIT_MIN_LINES or crossing > GUTTER_MAX_CROSS * len(side):
                continue
            part = [u for u in units if ((u.bottom + u.top) / 2 >= y) == above]
            gutter = _gutter(part, width)
            if gutter is not None and gutter[0] <= centre <= gutter[1]:
                top = [u for u in units if (u.bottom + u.top) / 2 >= y]
                bottom = [u for u in units if (u.bottom + u.top) / 2 < y]
                return _split_zone(top, width) + _split_zone(bottom, width)
    return [units]


def _layout(
    units: list[Unit], spaced: set[tuple[int, int]], rtl: bool, width: float, height: float,
    header: bool,
) -> str:  # fmt: skip
    head: list[str] = []
    if header:
        top_units, units = _split_header(units, height)
        head = _header_lines(top_units, rtl, spaced)
    if not units:
        return "\n".join(head)
    # Zones between page-wide empty bands are laid out one by one, each with its own gutter:
    # a full-width table above two columns must not hide the gutter of the columns.
    breaks = _band_breaks(_lines(units))
    zones: list[list[Unit]] = [[] for _ in range(len(breaks) + 1)]
    for u in units:
        centre = (u.bottom + u.top) / 2
        zones[sum(1 for y in breaks if centre < y)].append(u)
    out_lines: list[tuple[float, str]] = []
    for zone in zones:
        for part in _split_zone(zone, width) if zone else []:
            out_lines += _zone_lines(part, spaced, rtl, width)
    body = _join_paragraphs(out_lines)
    return "\n".join(head) + "\n\n" + body if head else body


def _join_paragraphs(lines: list[tuple[float, str]]) -> str:
    lines = [(top, text) for top, text in lines if text]
    if not lines:
        return ""
    gaps = [a[0] - b[0] for a, b in zip(lines, lines[1:], strict=False) if 0 < a[0] - b[0]]
    pitch = statistics.median(gaps) if gaps else 0.0
    out = [lines[0][1]]
    for (prev_top, _), (top, text) in zip(lines, lines[1:], strict=False):
        gap = prev_top - top
        # A jump back up (next column) or a large drop is a paragraph break.
        if pitch and (gap <= 0 or gap > PARAGRAPH_GAP * pitch):
            out.append("")
        out.append(text)
    return "\n".join(out)


def _body_chars(text: str) -> int:
    """Character count excluding the running-header paragraph."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) >= 2 and re.search(r"JOURNAL OFFICIEL|الجريدة الرسمية", paras[0]):
        return sum(len(p) for p in paras[1:])
    return sum(len(p) for p in paras)


def layout_pages_with_sparse(
    data: bytes, rtl: bool, *, sparse_chars: int = 120
) -> tuple[list[str], list[int]]:
    """``layout_pages`` plus 1-based page numbers that are image-backed and sparse."""
    doc = pdfium.PdfDocument(data)
    try:
        pages: list[str] = []
        sparse_images: list[int] = []
        for idx, page in enumerate(doc, 1):
            text = page_text(page, rtl)
            pages.append(text)
            if _body_chars(text) < sparse_chars and any(page.get_objects(filter=[3])):
                sparse_images.append(idx)
            page.close()
        return pages, sparse_images
    finally:
        doc.close()


def layout_pages(data: bytes, rtl: bool) -> list[str]:
    pages, _ = layout_pages_with_sparse(data, rtl)
    return pages

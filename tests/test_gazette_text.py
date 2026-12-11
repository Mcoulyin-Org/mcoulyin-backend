from workbench.ingest import gazette_layout as gl
from workbench.ingest.gazette_layout import Unit
from workbench.ingest.gazette_text import fold, score

FORWARD = "المادة 2 : ينشر هذا المرسوم في الجريدة الرسمية للجمهورية الجزائرية الموافق"
# What xberg returns for the 2020-2024 Arabic issues: visual order, ligatures kept logical.
REVERSED = "يرئازلجا ةيروهملجا ةيمسرلا ةديرلجا في موسرلما اذه رشني : 2 ةدالما قفاولما"


def test_fold_normalizes_presentation_forms_digits_and_marks() -> None:
    assert fold("ﺍﳌﻮﺍﻓﻖ ٥ ﺟﺎﻧﻔﻲ") == "الموافق 5 جانفي"
    assert fold("أوّل‏المـادة") == "اولالمادة"


def test_score_tells_forward_from_reversed_arabic() -> None:
    assert score("layout", [FORWARD * 10]).forward
    assert not score("layout", [REVERSED * 10]).forward


# --- layout: synthetic glyph boxes (x grows to the right, y grows upwards) -----------------


def _word(text: str, right: float, y: float, w: float = 5.0, h: float = 7.0, start: int = 0):
    """Arabic word laid out right to left: first letter rightmost."""
    units = []
    for i, ch in enumerate(text):
        r = right - i * w
        units.append(Unit(ch, r - w, r, y, y + h, id=start + i))
    return units


def _ltr(text: str, left: float, y: float, w: float = 4.0, h: float = 7.0, start: int = 0):
    return [
        Unit(ch, left + i * w, left + (i + 1) * w, y, y + h, id=start + i)
        for i, ch in enumerate(text)
    ]


def test_rtl_line_orders_words_and_keeps_numbers_left_to_right() -> None:
    # On the page, right to left: "المادة" then "2008" (digits drawn left to right).
    units = _word("المادة", 300, 100) + _ltr("2008", 250, 100, start=10)
    spaced = {(5, 10), (10, 5)}  # a space glyph between the word and the number
    assert gl._line_text(units, True, spaced) == "المادة 2008"


def test_dash_between_numbers_separates_runs() -> None:
    # Visually "416-08" left to right is "رقم 08-416" in reading order.
    units = _word("رقم", 300, 100) + _ltr("416-08", 240, 100, start=10)
    assert gl._line_text(units, True, {(2, 10), (10, 2)}).endswith("08-416")
    units = _word("رقم", 300, 100) + _ltr("1090,00", 240, 100, start=10)
    assert gl._line_text(units, True, {(2, 10), (10, 2)}).endswith("1090,00")


def test_kashida_stays_inside_the_word_and_is_dropped() -> None:
    units = _word("بعـــنوان", 300, 100)
    assert gl._line_text(units, True, set()) == "بعنوان"


def test_descenders_and_marks_join_their_line() -> None:
    line1 = _word("الاجتماعي", 300, 100)
    line1[-1].bottom, line1[-1].top = 95.0, 103.0  # final yeh hangs below the line
    comma = Unit("،", 250, 252, 98.5, 100.5, id=50)
    line2 = _word("الوطني", 300, 88, start=100)
    lines = gl._lines([*line1, comma, *line2])
    assert sorted(len(ln) for ln in lines) == [len(line2), len(line1) + 1]


def test_gutter_found_between_two_columns() -> None:
    right = _word("اول", 500, 100)
    left = _word("ثاني", 200, 100, start=10)
    units = right + left + _word("اخير", 500, 88, start=20)
    gutter = gl._gutter(units, 595.0)
    assert gutter is not None and 200 < gutter[0] < gutter[1] < 485


def test_ligatures_stored_in_visual_order_are_flipped() -> None:
    page = [Unit("لم", 0, 5, 0, 7), Unit("لا", 5, 9, 0, 7), Unit("خمل", 9, 14, 0, 7)]
    gl._orient_ligatures(page)  # lam starts 2, ends 1: reading order, unchanged
    assert [u.text for u in page] == ["لم", "لا", "خمل"]
    page = [Unit("مل", 0, 5, 0, 7), Unit("ال", 5, 9, 0, 7)]
    gl._orient_ligatures(page)
    assert [u.text for u in page] == ["لم", "لا"]


def test_header_is_cut_at_the_gap_under_it() -> None:
    header = _word("الجريدة", 400, 805, start=0)
    body = _word("المادة", 400, 760, start=20)
    head, rest = gl._split_header(header + body, 842.0)
    assert {u.id for u in head} == {u.id for u in header}
    assert {u.id for u in rest} == {u.id for u in body}


def test_gap_after_connecting_letter_is_a_space_after_alef_it_is_not() -> None:
    # "في" then "مجال": yeh connects, so a 3 pt gap after it ends the word.
    units = _word("في", 300, 100) + _word("مجال", 287, 100, start=10)
    assert gl._line_text(units, True, set()) == "في مجال"
    # "الدا" + 3 pt gap + "ر": alef never connects, a gap after it stays inside the word.
    units = _word("الدا", 300, 100) + _word("ر", 277, 100, start=10)
    assert gl._line_text(units, True, set()) == "الدار"


def test_no_lone_letter_words_except_waw() -> None:
    units = _word("ا", 300, 100) + _word("لمسبق", 285, 100, start=10)
    assert gl._line_text(units, True, set()) == "المسبق"


def test_letter_spaced_line_trusts_the_pdf_spaces() -> None:
    # Every letter 4 pt apart (tracking); the PDF marks the one real space.
    units = []
    for i, ch in enumerate("ماليةعامة"):
        r = 300 - i * 9
        units.append(Unit(ch, r - 5, r, 100, 107, id=i))
    assert gl._line_text(units, True, {(4, 5), (5, 4)}) == "مالية عامة"


def test_sideways_glyphs_are_turned_upright() -> None:
    # Text drawn reading bottom to top on a portrait page (PDFium angle 270).
    a = Unit("A", 100, 107, 200, 205, angle=270)
    b = Unit("B", 100, 107, 206, 211, angle=270)
    w, h = gl._upright([a, b], 270, 595.0, 842.0)
    assert (w, h) == (842.0, 595.0)
    assert a.left < b.left and a.bottom == b.bottom


def test_page_wide_gaps_split_zones() -> None:
    top = [_word("اعلى", 500, 700, start=0), _word("يسار", 200, 700, start=10)]
    bottom = [_word("اسفل", 500, 660, start=20)]  # 33 pt of empty page between: a new zone
    tight = [_word("قريب", 500, 690, start=30)]  # 3 pt: same zone
    assert len(gl._band_breaks([*top, *bottom])) == 1
    assert gl._band_breaks([*top, *tight]) == []


def test_numeric_table_is_not_split_by_gutter() -> None:
    # Budget table: French labels on the left, multi-column numbers on the right.
    units: list[Unit] = []
    uid = 0
    for row in range(6):
        y = 700 - row * 14
        units += _ltr("Ministere", 60, y, w=6.0, start=uid)
        uid += 20
        units += _ltr("123456789", 360, y, w=6.0, start=uid)
        uid += 20
    assert gl._gutter(units, 595.0) is None


def test_combining_accent_attaches_to_its_vowel() -> None:
    # "Fait a" with a combining grave accent whose midpoint sits 0.5 pt left of 'a'.
    units = _ltr("Fait", 60, 100, w=5.0, start=0) + _ltr("a", 88, 100, w=5.0, start=10)
    grave = Unit("\u0300", 87.5, 89.5, 106.0, 108.0, id=20)
    spaced = {(3, 10), (10, 3)}
    assert gl._line_text([*units, grave], False, spaced) == "Fait a\u0300"


def test_dot_leaders_keep_arabic_page_number_at_line_end() -> None:
    # Visually right-to-left: "سنة" then "2020" then "......" then page "4".
    units = (
        _word("سنة", 500, 100, start=0)
        + _ltr("2020", 440, 100, start=10)
        + _ltr("......", 300, 100, w=2.5, start=20)
        + _ltr("4", 260, 100, start=40)
    )
    out = gl._line_text(units, True, {(2, 10), (10, 2)})
    assert out.endswith("4") and "2020" in out


def test_tatweel_does_not_collapse_line_height() -> None:
    # Stretched Arabic line with many 0.9 pt tatweel glyphs must keep normal word spacing.
    units = _word("المادة", 400, 100, w=5.0, h=7.5, start=0)
    for k in range(20):
        x = 360 - k * 2.0
        units.append(Unit("ـ", x - 2.0, x, 101.0, 101.9, id=50 + k))
    units += _ltr("10", 300, 100, w=4.5, h=7.5, start=100)
    assert gl._line_text(units, True, set()) == "المادة 10"


def test_header_cut_when_body_starts_below_header_zone() -> None:
    # Header at top 5% (y=795..810), body starts at 13% down (y=725..735, below HEADER_ZONE).
    header = _ltr("JOURNAL", 100, 795, start=0)
    body = _ltr("DECRETS", 100, 725, start=20)
    head, rest = gl._split_header(header + body, 842.0)
    assert {u.id for u in head} == {u.id for u in header}
    assert {u.id for u in rest} == {u.id for u in body}


def _decree_over_table(table_left: float = 60.0) -> list[Unit]:
    """Ten rows of two columns, then 12 pt lower (< BAND_GAP) a table whose rows span the page."""
    units: list[Unit] = []
    uid = 0
    for row in range(10):
        y = 700 - row * 14
        units += _ltr(f"gauche{row}", 60, y, start=uid)
        units += _ltr(f"droite{row}", 320, y, start=uid + 20)
        uid += 40
    for row in range(6):  # top of the first row is 12 pt under the last column row
        y = 555 - row * 14
        units += _ltr(f"ligne{row}" + "." * 110, table_left, y, start=uid)
        uid += 200
    return units


def test_columns_above_a_close_annex_table_keep_their_gutter() -> None:
    units = _decree_over_table()
    assert gl._gutter(units, 595.0) is None  # the table rows cross the gutter
    assert len(gl._split_zone(units, 595.0)) == 2
    text = gl._layout(units, set(), False, 595.0, 842.0, header=False)
    # The left column is read to its end before the right one, then the table.
    assert text.index("gauche9") < text.index("droite0") < text.index("ligne0")


def test_table_header_with_a_gap_off_centre_is_not_split() -> None:
    # A budget table's header and first rows: short labels, a heading across the centre on two
    # rows only, amounts at x 400. The widest empty band (x 331-399) is the amounts column, not
    # a gutter across the centre. Dot-leader rows across the page follow, 12 pt lower.
    units: list[Unit] = []
    uid = 0
    for row in range(8):
        y = 700 - row * 14
        units += _ltr("Libelles", 60, y, start=uid)  # x 60-92
        if row < 2:
            units += _ltr("SERVICESCENTRAUX" + "X" * 9, 230, y, start=uid + 50)  # x 230-330
        units += _ltr("CREDITS", 400, y, start=uid + 100)
        uid += 200
    for row in range(6):
        units += _ltr("chapitre" + "." * 110, 60, 589 - 12 - row * 14, start=uid)
        uid += 200
    assert gl._gutter(units, 595.0) is None
    assert gl._split_zone(units, 595.0) == [units]

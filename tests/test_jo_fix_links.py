import importlib.util
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from workbench.ingest import legal_chunk as lc

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _text(text_type, number=None, day=None, title=None):
    return SimpleNamespace(text_type=text_type, number=number, text_date=day, title=title)


def test_other_texts_are_named_from_their_heading():
    reg_fr = _text("autre", "20-01", date(2020, 3, 15), "Règlement n° 20-01 du 20 Rajab 1441")
    reg_ar = _text("autre", "20-01", date(2020, 3, 15), "نظام رقم ٢0-0١ مؤرّخ في 20 رجب عام 1441")
    assert lc.citation_text(reg_fr, "fr") == "Règlement n° 20-01"
    assert lc.citation_text(reg_ar, "ar") == "النظام رقم 20-01"
    assert lc.citation_text(_text("autre", None, date(2020, 12, 30), "CONSTITUTION"), "fr") == (
        "Constitution"
    )
    assert lc.citation_text(_text("autre", None, None, "دستور الجمهورية"), "ar") == "الدستور"


def test_feminine_arabic_names_agree_with_the_date():
    deliberation = _text("autre", None, date(2021, 9, 17), "مداولة مؤرّخة في 10 صفر عام 1443")
    assert lc.citation_text(deliberation, "ar") == "المداولة المؤرخة في 17 سبتمبر 2021"
    assert lc.citation_text(_text("arrete", None, date(2021, 9, 17)), "ar") == (
        "القرار المؤرخ في 17 سبتمبر 2021"
    )


def test_unknown_other_texts_and_titleless_callers_keep_the_generic_name():
    assert lc.citation_text(_text("autre", "25-9001", None, "Avis de concours"), "fr") == (
        "Texte n° 25-9001"
    )
    no_title = SimpleNamespace(text_type="autre", number="25-9001", text_date=None)
    assert lc.citation_text(no_title, "ar") == "النص رقم 25-9001"


def _p(pid, page=1, part=0, number=None, day="2025-01-05"):
    lang = "fr" if pid[0] == "f" else "ar"
    return {
        "passage_id": pid,
        "language": lang,
        "text_number": number,
        "text_date": day,
        "page_start": page,
        "part": part,
        "twin_id": None,
    }


def test_link_twins_pairs_texts_the_editions_key_differently():
    link = _script("jo_build").link_twins
    fr = [
        _p("f2025090.dec-20250105-1.art1.0", 4),
        _p("f2025090.dec-20250105-2.art1.0", 6),
        _p("f2025090.dex-25-9001.art1.0", 8, number="25-9001"),
    ]
    ar = [
        _p("a2025090.arr-20250105-1.art1.0", 4),
        _p("a2025090.arr-20250105-2.art1.0", 6),
        _p("a2025090.dex-20250105-3.art1.0", 8, number="25-9001"),
    ]
    assert link(fr, ar) == 3
    assert [p["twin_id"] for p in fr] == [p["passage_id"] for p in ar]
    assert [p["twin_id"] for p in ar] == [p["passage_id"] for p in fr]


def test_link_twins_aligns_leftover_articles_only_when_the_counts_match():
    link = _script("jo_build").link_twins
    fr = [_p("f2025090.loi-25-9001.art1.0"), _p("f2025090.loi-25-9001.art2.0")]
    ar = [_p("a2025090.loi-25-9001.art1.0"), _p("a2025090.loi-25-9001.art2bis.0")]
    link(fr, ar)
    assert fr[1]["twin_id"] == "a2025090.loi-25-9001.art2bis.0"
    fr.append(_p("f2025090.loi-25-9001.art3.0"))
    for p in fr + ar:
        p["twin_id"] = None
    link(fr, ar)
    assert fr[0]["twin_id"] == "a2025090.loi-25-9001.art1.0"
    assert fr[1]["twin_id"] is None and fr[2]["twin_id"] is None


def test_link_twins_falls_back_to_part_zero():
    link = _script("jo_build").link_twins
    fr = [_p("f2025090.loi-25-9001.art1.0"), _p("f2025090.loi-25-9001.art1.1", part=1)]
    ar = [_p("a2025090.loi-25-9001.art1.0")]
    link(fr, ar)
    assert [p["twin_id"] for p in fr] == ["a2025090.loi-25-9001.art1.0"] * 2
    assert ar[0]["twin_id"] == "f2025090.loi-25-9001.art1.0"


def test_refresh_updates_both_fields_and_is_idempotent():
    refresh = _script("jo_fix_links").refresh
    meta = {"text_type": "autre", "text_number": "20-01", "text_date": "2020-03-15"}
    fr = [
        {
            **_p("f2020017.autre-20-01.art1.0"),
            **meta,
            "citation_text": "Texte n° 20-01",
            "text_title": "Règlement n° 20-01 du 20 Rajab 1441",
        }
    ]
    ar = [
        {
            **_p("a2020017.autre-20-01.art1.0"),
            **meta,
            "citation_text": "النص رقم 20-01",
            "text_title": "نظام رقم 20-01 مؤرّخ في 20 رجب عام 1441",
        }
    ]
    changed_fr, changed_ar = refresh(fr, ar)
    assert fr[0]["citation_text"] == "Règlement n° 20-01" and changed_fr == fr
    assert ar[0]["citation_text"] == "النظام رقم 20-01" and changed_ar == ar
    assert fr[0]["twin_id"] == ar[0]["passage_id"]
    assert refresh(fr, ar) == ([], [])

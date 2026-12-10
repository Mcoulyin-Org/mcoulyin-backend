import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import httpx
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "jo_scrape.py"
_spec = importlib.util.spec_from_file_location("jo_scrape_script", _SCRIPT)
script = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = script  # dataclasses look the module up
_spec.loader.exec_module(script)

# Front-page text as xberg extracts it from real issues (public gazette pages).
F2020001_PAGE1 = (
    "N° 01\n\n59ème ANNEE \n\nDimanche 9 Joumada El Oula  1441\n\n"
    "Correspondant au 5 janvier 2020\n\nJOURNAL OFFICIEL"
)
# Logical order, presentation-form glyphs (A2026080).
A2026080_PAGE1 = (
    "ﺍﻷﺭﺑﻌﺎء 8 ﺟﻤﺎﺩﻯ ﺍﻟﺜﺎﻧﻴﺔ ﻋﺎﻡ 1448 ﻫـ ﺍﻟﻌﺪﺩ 80\n\n"
    "ﺍﳌﻮﺍﻓﻖ 18 ﻧﻮﻓﻤﺒﺮ ﺳﻨﺔ 2026 ﻡ ﺍﻟﺴﻨﺔ ﺍﻟﺜﺎﻟﺜﺔ ﻭﺍﻟﺴﺘﻮﻥ"
)
# Visual (reversed) order with Arabic-Indic digits (A2020001).
A2020001_PAGE1 = (
    "ـه ١٤٤١ ماع لىولأا ىدامج ٩ دحلأا لولأا ددعلا\n"
    "م 2020 ةنس يفناج ٥ قفاولما نوسملخاو ةعباسلا ةنسلا"
)


@pytest.mark.parametrize(
    ("page1", "edition", "expected"),
    [
        (F2020001_PAGE1, "F", date(2020, 1, 5)),
        ("Correspondant au 1er décembre 2024", "F", date(2024, 12, 1)),
        ("Correspondant au 12 aout 2021", "F", date(2021, 8, 12)),
        (A2026080_PAGE1, "A", date(2026, 11, 18)),
        (A2020001_PAGE1, "A", date(2020, 1, 5)),
        ("الموافق أوّل جويلية سنة 2023 م", "A", date(2023, 7, 1)),
        ("م 2020 ةنس تشغ 2 قفاولما", "A", date(2020, 8, 2)),  # A2020045, reversed
        ("م 2020 ةنسربمتبس 27قفاولما نوسملخاو", "A", date(2020, 9, 27)),  # A2020057
        ("JOURNAL OFFICIEL sans date", "F", None),
        ("ﺍﻷﺭﺑﻌﺎء 8 ﺟﻤﺎﺩﻯ ﺍﻟﺜﺎﻧﻴﺔ ﻋﺎﻡ 1448 ﻫـ", "A", None),  # Hijri only
    ],
)
def test_parse_issue_date(page1, edition, expected) -> None:
    assert script.parse_issue_date(page1, edition) == expected


def test_window_bounds() -> None:
    assert script.in_window(date(2020, 1, 1))
    assert script.in_window(date(2026, 11, 30))
    assert not script.in_window(date(2026, 12, 1))
    assert not script.in_window(date(2019, 12, 31))
    assert not script.in_window(None)


def test_urls_and_paths() -> None:
    assert script.issue_url("A", 2020, 1) == (
        "https://www.joradp.dz/FTP/JO-ARABE/2020/A2020001.pdf"
    )
    assert script.pdf_path(Path("data"), "F", 2026, 80) == Path("data/pdf/2026/F2026080.pdf")
    assert script.parse_years("2020-2022") == [2020, 2021, 2022]


def _fake_site(existing: set[str], hits: list[str]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[-1].removesuffix(".pdf")
        hits.append(name)
        if name in existing:
            return httpx.Response(200, content=b"%PDF-1.4 " + name.encode())
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def _run(tmp_path, existing, hits, monkeypatch, max_misses=3):
    async def fake_inspect(data, name, edition):
        return script.PdfInfo(pages=2, issue_date=date(2026, 1, int(Path(name).stem[-3:])))

    monkeypatch.setattr(script, "inspect_pdf", fake_inspect)
    manifest = script.load_manifest(tmp_path / "manifest.jsonl")
    async with httpx.AsyncClient(transport=_fake_site(existing, hits)) as client:
        s = script.Scraper(client, tmp_path, manifest, 2, max_misses, None)
        await s.series("F", 2026)
    script.write_manifest(tmp_path / "manifest.jsonl", manifest)
    return s


async def test_series_stops_after_misses_and_resumes_without_downloading(
    tmp_path, monkeypatch
) -> None:
    # Issue 003 is missing: a single gap must not end the year.
    existing = {"F2026001", "F2026002", "F2026004"}
    hits: list[str] = []
    first = await _run(tmp_path, existing, hits, monkeypatch)

    assert first.new_downloads == 3
    assert hits == ["F2026001", "F2026002", "F2026003", "F2026004"] + [
        "F2026005", "F2026006", "F2026007"
    ]  # fmt: skip
    rows = [json.loads(x) for x in (tmp_path / "manifest.jsonl").read_text().splitlines()]
    assert [r["issue"] for r in rows] == [1, 2, 4]
    assert all(r["status"] == "ok" and len(r["sha256"]) == 64 for r in rows)
    manifest_before = (tmp_path / "manifest.jsonl").read_text()

    hits.clear()
    second = await _run(tmp_path, existing, hits, monkeypatch)

    assert second.new_downloads == 0
    assert hits == ["F2026003", "F2026005", "F2026006", "F2026007"]  # only probes for gaps
    assert (tmp_path / "manifest.jsonl").read_text() == manifest_before


async def test_out_of_window_issue_is_kept_but_flagged(tmp_path, monkeypatch) -> None:
    async def fake_inspect(data, name, edition):
        return script.PdfInfo(pages=2, issue_date=date(2026, 12, 2))

    monkeypatch.setattr(script, "inspect_pdf", fake_inspect)
    manifest: dict = {}
    async with httpx.AsyncClient(transport=_fake_site({"F2026001"}, [])) as client:
        await script.Scraper(client, tmp_path, manifest, 1, 1, None).series("F", 2026)

    assert manifest["F2026001"]["status"] == "out_of_window"
    assert (tmp_path / "pdf" / "2026" / "F2026001.pdf").exists()


def test_issue_url_matches_the_passage_contract() -> None:
    from workbench.legal.models import joradp_url

    for edition, year, issue in (("F", 2020, 1), ("A", 2026, 80)):
        page_url = joradp_url(edition, year, issue, 8)
        assert page_url == script.issue_url(edition, year, issue) + "#page=8"

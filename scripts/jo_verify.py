"""Prove the scraped Journal Officiel collection is complete, intact and readable as text.

    uv run python scripts/jo_verify.py                  # all checks (network + OCR)
    uv run python scripts/jo_verify.py --offline        # skip the checks that call joradp.dz

Writes ``data/verify/report.md`` (one PASS/FAIL line per check, then the details),
``data/verify/issues.jsonl`` (per-issue extraction stats) and ``data/verify/spotcheck.html``
(page images next to their extracted text, for a human to confirm by eye).

A. The download
  A1 sizes     every file's size equals the server's Content-Length (HEAD)
  A2 resample  a random sample re-downloaded has the same sha256
  A3 readable  every PDF opens, with the page count the manifest records
  A4 numbering issue numbers have no gaps; the 5 numbers after the last one are 404
  A5 parity    the French and Arabic editions have the same issue numbers
  A6 dates     every issue has a date, in its folder's year, never going backwards,
               the same in both editions; the window edges are where they should be

B. The text (read with ``gazette_layout``: glyph positions, columns, bidi)
  B1 direction every issue reads in the right direction (Arabic: forward marker words)
  B2 articles  each Arabic issue has as many article headings as its French twin
  B3 sequence  article numbers run 1, 2, 3 … inside each text, and the Arabic sequence is the
               French one (columns read out of order break both)
  B4 numbers   the text numbers cited in an Arabic issue ("رقم 08-416") are the French twin's
               ("n° 08-416"): digits in the right order
  B5 readers   French: an independent reader (xberg) agrees with ours
  B6 ocr       sampled pages: the text agrees with an OCR of the rendered page
  B7 spotcheck HTML sheet for a human check (not scored)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import html
import importlib.util
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

import httpx
import pypdfium2 as pdfium
import xberg

from workbench.ingest.gazette_text import cached_reading, fold, xberg_pages

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("jo_scrape", ROOT / "scripts" / "jo_scrape.py")
jo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = jo
_spec.loader.exec_module(jo)

SEED = 20261210  # fixed, so two runs check the same sample
OCR_DPI = 200
# Article headings, not references: "Art. 5. —", "Article 1er. —" / "المادة 5 :", "المادة الأولى :".
# French headings start a line with a capital "Art." / "Article" (references are "l'article 5");
# the dash after "Art. 5." is often missing in annexes and model contracts. Amending texts quote
# the new wording of an article ("« Art. 9. — …"), and the Arabic pattern counts those too.
FR_ARTICLE = re.compile(
    r"(?m)^[ \t]*(?:[«\"“]\s*)?(?:Art\.|Article)\s*(1er|\d+)(?:\s*(bis|ter|quater))?"
    r"(?:\s*\.|\s+[—–])"
)
# Letters may be spaced in bold justified headings ("الماد ة 2 :") in other readers' output.
AR_ARTICLE = re.compile(
    r"ا\s*ل\s*م\s*ا\s*د\s*ة\s+(\d+|ا\s*ل\s*ا\s*و\s*ل\s*ى)(\s+م\s*ك\s*ر\s*ر)?\s*:"
)
# Text numbers: "n° 08-416" / "رقم 08-416" (YY-NNN).
FR_NUMBER = re.compile(r"\bn°\s*(\d{2})\s*-\s*(\d{1,4})\b")
AR_NUMBER = re.compile(r"رقم\s*(\d{1,4})\s*[-–]\s*(\d{1,4})\b")

# Pass thresholds, fixed before the full run (PRD: correctness over feature count).
MIN_ARTICLE_RATIO = 0.95  # B2: AR/FR headings, whole collection
MIN_ISSUE_ARTICLE_RATIO = 0.8  # B2: an issue pair below this is listed
MIN_SEQUENCE_MATCH = 0.95  # B3: median AR-vs-FR article sequence similarity
MAX_EXTRA_BREAKS = 0.01  # B3: Arabic break rate may exceed the French one by this much
MIN_NUMBER_RECALL = 0.95  # B4: FR text numbers also found, same order, in the AR twin
MIN_READER_F1 = 0.95  # B5: median trigram F1 of our reading vs xberg's (where xberg is forward)
# B6: trigram F1 with OCR. French OCR is near perfect, so a faithful page scores > 0.85. The
# fast Arabic Tesseract model is itself only ~0.65 accurate, so for Arabic the check can only
# prove "same content, not reversed" (a reversed page scores < 0.3).
MIN_OCR_F1 = {"F": 0.85, "A": 0.5}
# ... unless an independent reader (xberg) agrees with our text on that page at least this well.
MIN_PAGE_READER_F1 = 0.98


@dataclass
class Check:
    code: str
    title: str
    passed: bool | None = None  # None = skipped
    summary: str = ""
    details: list[str] = field(default_factory=list)


def key(r: dict) -> str:
    return jo.stem(r["edition"], r["year"], r["issue"])


def local_path(data_dir: Path, r: dict) -> Path:
    return jo.pdf_path(data_dir, r["edition"], r["year"], r["issue"])


# --- A. the download ---------------------------------------------------------------------


async def check_sizes(client: httpx.AsyncClient, rows: list[dict], sem) -> Check:
    c = Check("A1", "File sizes match the server (HEAD Content-Length)")

    async def head(r):
        async with sem:
            resp = await client.head(r["url"])
        return r, resp.status_code, resp.headers.get("content-length")

    async def confirm(r) -> str:
        async with sem:
            resp = await client.get(r["url"])
        return hashlib.sha256(resp.content).hexdigest()

    results = await asyncio.gather(*(head(r) for r in rows), return_exceptions=True)
    bad = flaky = 0
    for res in results:
        if isinstance(res, Exception):
            bad += 1
            c.details.append(f"HEAD failed: {res!r}")
            continue
        r, status, length = res
        if status == 200 and length is not None and int(length) == r["bytes"]:
            continue
        # joradp.dz sometimes answers HEAD with a wrong Content-Length (seen on 7 files on
        # 10 Dec 2026, each identical when downloaded). Only a download decides.
        try:
            same = await confirm(r) == r["sha256"]
        except httpx.HTTPError as exc:
            same, status = False, f"{status}, GET failed: {exc!r}"
        if same:
            flaky += 1
            c.details.append(
                f"{key(r)}: HEAD said {length} B, the download is identical to ours "
                f"({r['bytes']} B, same sha256)"
            )
        else:
            bad += 1
            c.details.append(f"{key(r)}: HTTP {status}, server {length} B, local {r['bytes']} B")
    c.passed = bad == 0
    c.summary = f"{len(rows) - bad}/{len(rows)} files match" + (
        f" ({flaky} confirmed by download after a wrong HEAD size)" if flaky else ""
    )
    return c


async def check_resample(client, rows, sem, share: float) -> Check:
    c = Check("A2", f"Re-downloaded sample ({share:.0%}) has the same sha256")
    sample = random.Random(SEED).sample(rows, max(1, round(len(rows) * share)))

    async def get(r):
        async with sem:
            resp = await client.get(r["url"])
        return r, hashlib.sha256(resp.content).hexdigest()

    bad = 0
    for res in await asyncio.gather(*(get(r) for r in sample), return_exceptions=True):
        if isinstance(res, Exception):
            bad += 1
            c.details.append(f"download failed: {res!r}")
        elif res[1] != res[0]["sha256"]:
            bad += 1
            c.details.append(f"{key(res[0])}: sha256 differs from the server's copy")
    c.passed = bad == 0
    c.summary = f"{len(sample) - bad}/{len(sample)} identical"
    return c


def check_readable(data_dir: Path, rows: list[dict]) -> Check:
    c = Check("A3", "Every PDF opens, with the manifest's page count and sha256")
    bad = 0
    for r in rows:
        path = local_path(data_dir, r)
        try:
            data = path.read_bytes()
            doc = pdfium.PdfDocument(data)
            pages = len(doc)
            doc.close()
        except Exception as exc:  # pdfium boundary
            bad += 1
            c.details.append(f"{key(r)}: cannot open ({exc})")
            continue
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            bad += 1
            c.details.append(f"{key(r)}: local file changed since the manifest was written")
        elif pages != r["pages"] or pages == 0:
            bad += 1
            c.details.append(f"{key(r)}: {pages} pages, manifest says {r['pages']}")
    c.passed = bad == 0
    c.summary = f"{len(rows) - bad}/{len(rows)} files OK"
    return c


def series(rows: list[dict]) -> dict[tuple[str, int], list[dict]]:
    out: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in rows:
        out[(r["edition"], r["year"])].append(r)
    for s in out.values():
        s.sort(key=lambda r: r["issue"])
    return out


async def check_numbering(client, rows: list[dict], sem, online: bool) -> Check:
    c = Check("A4", "Issue numbers have no gaps and the series really ends")
    by_series = series(rows)
    gaps = 0
    for (ed, year), s in sorted(by_series.items()):
        missing = sorted(set(range(1, s[-1]["issue"] + 1)) - {r["issue"] for r in s})
        if missing:
            gaps += len(missing)
            c.details.append(f"{ed}{year}: missing issue numbers {missing}")
    tail_hits = 0
    if online:

        async def probe(ed, year, n):
            async with sem:
                resp = await client.head(jo.issue_url(ed, year, n))
            return ed, year, n, resp.status_code

        probes = [
            probe(ed, year, s[-1]["issue"] + k)
            for (ed, year), s in by_series.items()
            for k in range(1, jo.DEFAULT_MAX_MISSES + 1)
        ]
        for ed, year, n, status in await asyncio.gather(*probes):
            if status != 404:
                tail_hits += 1
                c.details.append(f"{jo.stem(ed, year, n)} exists (HTTP {status}) past the end")
    c.passed = gaps == 0 and tail_hits == 0
    ends = "checked" if online else "not checked (offline)"
    c.summary = f"{len(by_series)} series, {gaps} missing numbers, series ends {ends}"
    return c


def check_parity(rows: list[dict]) -> Check:
    c = Check("A5", "French and Arabic editions have the same issues")
    nums = defaultdict(set)
    for r in rows:
        nums[(r["edition"], r["year"])].add(r["issue"])
    years = sorted({r["year"] for r in rows})
    bad = 0
    for y in years:
        f, a = nums[("F", y)], nums[("A", y)]
        if f != a:
            bad += len(f ^ a)
            c.details.append(f"{y}: only FR {sorted(f - a)}, only AR {sorted(a - f)}")
        c.details.append(f"{y}: FR {len(f)} issues, AR {len(a)} issues")
    c.passed = bad == 0
    c.summary = f"{bad} issue(s) in one edition only"
    return c


def check_dates(rows: list[dict]) -> Check:
    c = Check("A6", "Issue dates are present, ordered, equal in FR and AR, window edges right")
    bad = 0
    by_key = {key(r): r for r in rows}
    for (ed, year), s in sorted(series(rows).items()):
        prev = None
        for r in s:
            d = r["issue_date"]
            if d is None:
                bad += 1
                c.details.append(f"{key(r)}: no date found on page 1")
                continue
            if d[:4] != str(year):
                bad += 1
                c.details.append(f"{key(r)}: dated {d}, outside its {year} folder")
            if prev and d < prev[1]:
                bad += 1
                c.details.append(f"{key(r)}: dated {d}, before issue {prev[0]} ({prev[1]})")
            prev = (r["issue"], d)
            if ed == "F":
                twin = by_key.get(jo.stem("A", year, r["issue"]))
                if twin and twin["issue_date"] != d:
                    bad += 1
                    c.details.append(f"{key(r)}: FR {d}, AR {twin['issue_date']}")
    lo, hi = jo.WINDOW
    for ed in ("F", "A"):
        dated = [r for r in rows if r["edition"] == ed and r["issue_date"]]
        if not dated:
            continue
        first = min(dated, key=lambda r: r["issue_date"])
        inside = [r for r in dated if r["status"] == "ok"]
        after = [r for r in dated if r["issue_date"] > hi.isoformat()]
        last_in = max(inside, key=lambda r: r["issue_date"])
        c.details.append(
            f"{ed}: first issue {key(first)} on {first['issue_date']}; last in window "
            f"{key(last_in)} on {last_in['issue_date']}; "
            + (
                f"first after the window {key(min(after, key=lambda r: r['issue_date']))}"
                if after
                else "no issue found after the window yet"
            )
        )
        if first["issue"] != 1 or date.fromisoformat(first["issue_date"]) > date(2020, 1, 15):
            bad += 1
            c.details.append(f"{ed}: the collection doesn't start with 2020's first issue")
        if (date.fromisoformat(last_in["issue_date"]) - hi).days < -14 and not after:
            bad += 1
            c.details.append(f"{ed}: last issue is >2 weeks before the window ends, none after")
    c.passed = bad == 0
    c.summary = f"{bad} date problem(s)"
    return c


# --- B. the text -------------------------------------------------------------------------


def _article_key(number: str, suffix: str | None) -> str:
    base = "1" if not number.isdigit() else str(int(number))
    return f"{base} bis" if suffix else base


def issue_stats(path: str, edition: str, text_dir: str) -> dict:
    """Everything B1-B5 need about one issue. Runs in a worker process."""
    reading = cached_reading(Path(path), edition, Path(text_dir))
    text = fold("\n".join(reading.pages))
    if edition == "F":
        articles = [_article_key(n, sfx) for n, sfx in FR_ARTICLE.findall(text)]
        numbers = sorted({f"{a}-{int(b)}" for a, b in FR_NUMBER.findall(text)})
    else:
        articles = [_article_key(n, sfx) for n, sfx in AR_ARTICLE.findall(text)]
        numbers = sorted({f"{a}-{int(b)}" for a, b in AR_NUMBER.findall(text)})
    # The second reader is only a reference for French (see B5); skip it for Arabic.
    xberg_f1 = None
    if edition == "F":
        other = asyncio.run(xberg_pages(Path(path).read_bytes()))
        xberg_f1 = round(trigram_f1("\n".join(other), "\n".join(reading.pages)), 4)
    return {
        "extractor": reading.extractor,
        "forward": reading.forward if edition == "A" else True,
        "markers": reading.markers,
        "letters": reading.letters,
        "pages": len(reading.pages),
        "empty_pages": [n for n, p in enumerate(reading.pages, 1) if len(p.strip()) < 200],
        "articles": articles,
        "numbers": numbers,
        "xberg_f1": xberg_f1,
    }


def read_all(data_dir: Path, rows: list[dict], workers: int, text_dir: Path) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    with ProcessPoolExecutor(workers) as pool:
        futures = {
            pool.submit(
                issue_stats, str(local_path(data_dir, r)), r["edition"], str(text_dir)
            ): key(r)
            for r in rows
        }
        for i, fut in enumerate(as_completed(futures), 1):
            stats[futures[fut]] = fut.result()
            if i % 50 == 0:
                print(f"  read {i}/{len(rows)} issues", flush=True)
    return stats


def pairs(rows, stats):
    """(French row, French stats, Arabic stats) for every issue present in both editions."""
    for r in rows:
        if r["edition"] == "F" and (twin := stats.get(jo.stem("A", r["year"], r["issue"]))):
            yield r, stats[key(r)], twin


def check_direction(rows, stats) -> Check:
    c = Check("B1", "Every issue's text reads in the right direction")
    bad = [key(r) for r in rows if not stats[key(r)]["forward"]]
    c.details += [f"{k}: Arabic marker words not found spelled forward" for k in bad]
    empty = sum(len(stats[key(r)]["empty_pages"]) for r in rows)
    pages = sum(stats[key(r)]["pages"] for r in rows)
    c.details.append(f"pages with < 200 characters of text (images/tables/blank): {empty}/{pages}")
    c.passed = not bad
    c.summary = f"{len(rows) - len(bad)}/{len(rows)} issues read forward"
    return c


def check_articles(rows, stats) -> Check:
    c = Check("B2", f"Arabic article headings = French twin's (≥ {MIN_ARTICLE_RATIO:.0%} overall)")
    per_year = defaultdict(lambda: [0, 0])
    flagged, n_pairs = [], 0
    for r, fr, ar in pairs(rows, stats):
        nf, na = len(fr["articles"]), len(ar["articles"])
        n_pairs += 1
        per_year[r["year"]][0] += nf
        per_year[r["year"]][1] += na
        if nf >= 5 and not MIN_ISSUE_ARTICLE_RATIO * nf <= na <= nf / MIN_ISSUE_ARTICLE_RATIO:
            flagged.append(f"{key(r)[1:]}: FR {nf} headings, AR {na}")
    total_f = sum(v[0] for v in per_year.values())
    total_a = sum(v[1] for v in per_year.values())
    ratio = total_a / max(1, total_f)
    c.details += [
        f"{y}: FR {f}, AR {a} ({a / max(1, f):.1%})" for y, (f, a) in sorted(per_year.items())
    ]
    c.details += [f"issue pair outside {MIN_ISSUE_ARTICLE_RATIO:.0%}: {x}" for x in flagged]
    c.passed = ratio >= MIN_ARTICLE_RATIO
    c.summary = (
        f"AR/FR {ratio:.1%} ({total_a}/{total_f}); {n_pairs - len(flagged)}/{n_pairs} pairs "
        f"within {MIN_ISSUE_ARTICLE_RATIO:.0%}"
    )
    return c


def sequence_breaks(articles: list[str]) -> tuple[int, int]:
    """(breaks, transitions): a transition is fine if it repeats, goes +1, or restarts at 1."""
    nums = [int(a.split()[0]) for a in articles if " " not in a]
    transitions = list(zip(nums, nums[1:], strict=False))
    breaks = sum(1 for a, b in transitions if b not in (a, a + 1, 1))
    return breaks, len(transitions)


def check_sequences(rows, stats) -> Check:
    c = Check("B3", "Article numbers run as in the French twin (no extra breaks in Arabic)")
    rates = {}
    for ed in ("F", "A"):
        br = tr = 0
        for r in rows:
            if r["edition"] == ed:
                b, t = sequence_breaks(stats[key(r)]["articles"])
                br, tr = br + b, tr + t
        rates[ed] = br / max(1, tr)
        c.details.append(f"{ed}: {br}/{tr} transitions break the 1, 2, 3 … order ({rates[ed]:.2%})")
    c.details.append(
        "Breaks present in both editions are the gazette's own structure (amending texts quote "
        "other texts' articles); extraction errors would show as extra breaks in one edition."
    )
    ratios = []
    for r, fr, ar in pairs(rows, stats):
        if len(fr["articles"]) >= 5:
            m = SequenceMatcher(None, fr["articles"], ar["articles"], autojunk=False).ratio()
            ratios.append(m)
            if m < 0.8:
                c.details.append(f"{key(r)[1:]}: AR/FR article sequences match {m:.0%}")
    ratios.sort()
    median = ratios[len(ratios) // 2] if ratios else 0.0
    extra = rates["A"] - rates["F"]
    c.passed = median >= MIN_SEQUENCE_MATCH and extra <= MAX_EXTRA_BREAKS
    c.summary = (
        f"median AR/FR sequence match {median:.1%} over {len(ratios)} pairs; "
        f"breaks FR {rates['F']:.2%}, AR {rates['A']:.2%}"
    )
    return c


def check_numbers(rows, stats) -> Check:
    c = Check("B4", "Text numbers cited in Arabic are the French twin's (same digit order)")
    found = total = swapped = 0
    per_year = defaultdict(lambda: [0, 0, 0])
    for r, fr, ar in pairs(rows, stats):
        fset, aset = set(fr["numbers"]), set(ar["numbers"])
        flipped = {"-".join(reversed(x.split("-"))) for x in aset}
        hit = len(fset & aset)
        flip = len((fset - aset) & {_norm_number(x) for x in flipped})
        found, total, swapped = found + hit, total + len(fset), swapped + flip
        y = per_year[r["year"]]
        y[0], y[1], y[2] = y[0] + hit, y[1] + len(fset), y[2] + flip
    for yr, (h, t, f) in sorted(per_year.items()):
        c.details.append(
            f"{yr}: {h}/{t} French numbers found in Arabic ({h / max(1, t):.1%}), {f} only reversed"
        )
    recall = found / max(1, total)
    c.passed = recall >= MIN_NUMBER_RECALL
    c.summary = f"{found}/{total} ({recall:.1%}) found in the right order; {swapped} only reversed"
    return c


def _norm_number(x: str) -> str:
    a, b = x.split("-")
    return f"{a}-{int(b)}" if b.isdigit() else x


def check_readers(rows, stats) -> Check:
    c = Check(
        "B5", f"French: our reading agrees with xberg's (median trigram F1 ≥ {MIN_READER_F1})"
    )
    vals = sorted((stats[key(r)]["xberg_f1"], key(r)) for r in rows if r["edition"] == "F")
    median = vals[len(vals) // 2][0] if vals else 0.0
    c.details.append(
        f"F: {len(vals)} issues, median F1 {median:.3f}, lowest "
        + ", ".join(f"{k} {v:.2f}" for v, k in vals[:5])
    )
    c.details.append(
        "Arabic is not compared: xberg is no reference for it (it reverses the 2020-2024 "
        "issues and, in the newer ones, splits words around kashida and moves the pieces; "
        "measured median F1 0.26 on the first full run). B2-B4 prove the Arabic against the "
        "French twin instead."
    )
    c.passed = median >= MIN_READER_F1
    c.summary = f"French median F1 {median:.3f} over {len(vals)} issues"
    return c


def _trigrams(text: str) -> Counter:
    s = re.sub(r"\W+", "", fold(text).lower())
    return Counter(s[i : i + 3] for i in range(len(s) - 2))


def trigram_f1(reference: str, candidate: str) -> float:
    a, b = _trigrams(reference), _trigrams(candidate)
    if not a or not b:
        return 0.0
    common = sum((a & b).values())
    p, r = common / sum(b.values()), common / sum(a.values())
    return 0.0 if common == 0 else 2 * p * r / (p + r)


def render_png(pdf: Path, page: int, dpi: int) -> bytes:
    doc = pdfium.PdfDocument(pdf)
    try:
        image = doc[page - 1].render(scale=dpi / 72).to_pil()
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        doc.close()


async def ocr_png(png: bytes, lang: str, tessdata: Path) -> str:
    config = xberg.ExtractionConfig(
        use_cache=False,
        force_ocr=True,
        ocr=xberg.OcrConfig(
            backend="tesseract",
            language=[lang],
            tessdata_path=str(tessdata),
            tesseract_config=xberg.TesseractConfig(
                language=[lang], psm=3, output_format="text", use_cache=False
            ),
        ),
    )
    request = xberg.ExtractInput(kind="bytes", bytes=png, mime_type="image/png", filename="p.png")
    result = await xberg.extract(request, config)
    return result.results[0].content if result.results else ""


def sample_pages(rows, stats, per_series: int) -> list[tuple[dict, int]]:
    rng = random.Random(SEED)
    picks = []
    for (_ed, _year), s in sorted(series(rows).items()):
        ok = [r for r in s if r["status"] == "ok"]
        for r in rng.sample(ok, min(per_series, len(ok))):
            text_pages = [
                n for n in range(1, stats[key(r)]["pages"] + 1)
                if n not in stats[key(r)]["empty_pages"]
            ]  # fmt: skip
            if text_pages:
                picks.append((r, rng.choice(text_pages)))
    return picks


async def check_ocr(
    data_dir, rows, stats, per_series, tessdata, text_dir
) -> tuple[Check, list[dict]]:
    c = Check("B6", "Text agrees with an OCR of the page (F ≥ 0.85 or readers agree, A ≥ 0.5)")
    samples = []
    pages_cache: dict[str, list[str]] = {}
    for r, page in sample_pages(rows, stats, per_series):
        k = key(r)
        if k not in pages_cache:
            pages_cache[k] = cached_reading(local_path(data_dir, r), r["edition"], text_dir).pages
        png = render_png(local_path(data_dir, r), page, OCR_DPI)
        ocr = await ocr_png(png, "fra" if r["edition"] == "F" else "ara", tessdata)
        text = pages_cache[k][page - 1]
        f1 = trigram_f1(ocr, text)
        # Two text readers agreeing exactly outvote the OCR (French only: xberg is no reference
        # for Arabic). Dense tables and tables of contents are where OCR goes wrong.
        reader = None
        if r["edition"] == "F":
            other = (await xberg_pages(local_path(data_dir, r).read_bytes()))[page - 1]
            reader = trigram_f1(other, text)
        samples.append(
            {"key": k, "page": page, "f1": f1, "reader": reader, "png": png, "text": text}
        )
        print(f"  ocr {k} p{page}: F1 {f1:.2f}", flush=True)
    low = [
        s
        for s in samples
        if s["f1"] < MIN_OCR_F1[s["key"][0]] and (s["reader"] or 0) < MIN_PAGE_READER_F1
    ]
    for s in samples:
        if s["f1"] < MIN_OCR_F1[s["key"][0]] and s not in low:
            c.details.append(
                f"{s['key']} page {s['page']}: OCR F1 {s['f1']:.2f}, but xberg agrees with our "
                f"text at {s['reader']:.3f}: the OCR is wrong (table or table of contents)"
            )
    by_ed = defaultdict(list)
    for s in samples:
        by_ed[s["key"][0]].append(s["f1"])
    for ed, f1s in sorted(by_ed.items()):
        f1s.sort()
        c.details.append(
            f"{ed}: {len(f1s)} pages, median F1 {f1s[len(f1s) // 2]:.2f}, min {f1s[0]:.2f}"
        )
    for s in low:
        c.details.append(f"{s['key']} page {s['page']}: F1 {s['f1']:.2f} (unexplained)")
    c.passed = not low
    c.summary = f"{len(samples) - len(low)}/{len(samples)} sampled pages agree"
    return c, samples


def write_spotcheck(path: Path, samples: list[dict], n: int) -> None:
    rng = random.Random(SEED + 1)
    picked = rng.sample(samples, min(n, len(samples)))
    parts = [
        "<!doctype html><meta charset=utf-8><title>JO spot check</title><style>"
        "body{font-family:system-ui;margin:16px}section{display:flex;gap:16px;margin:24px 0;"
        "border-top:2px solid #888;padding-top:8px}img{width:48%;border:1px solid #ccc}"
        "pre{width:48%;white-space:pre-wrap;font-size:13px;margin:0}"
        "pre.ar{direction:rtl;text-align:right;font-size:15px}</style>"
        "<h1>Spot check: does the extracted text say what the page says?</h1>"
        "<p>For each page, tick it in the team sheet if the text on the right matches the "
        "image (same words, right direction). Column order may differ.</p>"
    ]
    for s in picked:
        img = base64.b64encode(s["png"]).decode()
        cls = "ar" if s["key"].startswith("A") else ""
        parts.append(
            f"<h2>{s['key']} page {s['page']} (OCR F1 {s['f1']:.2f})</h2><section>"
            f"<img src='data:image/png;base64,{img}'><pre class='{cls}'>"
            f"{html.escape(s['text'])}</pre></section>"
        )
    path.write_text("\n".join(parts), encoding="utf-8")


# --- report ------------------------------------------------------------------------------


def render_report(checks: list[Check], rows: list[dict]) -> str:
    mark = {True: "PASS", False: "FAIL", None: "SKIP"}
    statuses = Counter(r["status"] for r in rows)
    out = [
        "# JO collection verification",
        "",
        f"Manifest: {len(rows)} files ({dict(statuses)}).",
        "",
        "| Check | Result | Summary |",
        "|---|---|---|",
    ]
    out += [f"| {c.code} {c.title} | **{mark[c.passed]}** | {c.summary} |" for c in checks]
    for c in checks:
        out += ["", f"## {c.code} {c.title}", "", f"**{mark[c.passed]}**: {c.summary}", ""]
        out += [f"- {d}" for d in c.details[:200]] or ["- nothing to report"]
        if len(c.details) > 200:
            out.append(f"- … {len(c.details) - 200} more")
    return "\n".join(out) + "\n"


async def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=jo.DATA_DIR)
    ap.add_argument("--offline", action="store_true", help="skip A1, A2 and the A4 end probe")
    ap.add_argument("--resample", type=float, default=0.05, help="share re-downloaded in A2")
    ap.add_argument("--ocr-pages", type=int, default=3, help="pages per (edition, year) in B3")
    ap.add_argument("--spotcheck", type=int, default=20, help="pages in the HTML sheet")
    ap.add_argument("--tessdata", type=Path, default=ROOT / "models" / "tessdata")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument(
        "--text-dir", type=Path, default=None, help="extracted text cache (default DATA/text)"
    )
    args = ap.parse_args()
    args.text_dir = args.text_dir or args.data_dir / "text"

    manifest = jo.load_manifest(args.data_dir / "manifest.jsonl")
    rows = sorted(
        (r for r in manifest.values() if r["sha256"]),
        key=lambda r: (r["edition"], r["year"], r["issue"]),
    )
    failed = [r for r in manifest.values() if not r["sha256"]]
    out_dir = args.data_dir / "verify"
    out_dir.mkdir(parents=True, exist_ok=True)
    checks: list[Check] = []

    sem = asyncio.Semaphore(jo.DEFAULT_CONCURRENCY)
    headers = {"User-Agent": jo.USER_AGENT}
    async with httpx.AsyncClient(timeout=jo.TIMEOUT, headers=headers) as client:
        if args.offline:
            checks += [Check("A1", "File sizes match the server"), Check("A2", "Re-download")]
        else:
            print("A1/A2: asking joradp.dz …")
            checks.append(await check_sizes(client, rows, sem))
            checks.append(await check_resample(client, rows, sem, args.resample))
        print("A3-A6 …")
        checks.append(check_readable(args.data_dir, rows))
        checks.append(await check_numbering(client, rows, sem, not args.offline))
    checks.append(check_parity(rows))
    checks.append(check_dates(rows))
    if failed:
        checks.append(
            Check("A0", "Downloads that failed", False, f"{len(failed)} file(s)",
                  [f"{key(r)}: {r.get('error')}" for r in failed])
        )  # fmt: skip

    print("B1-B5: reading every issue …")
    stats = read_all(args.data_dir, rows, args.workers, args.text_dir)
    checks.append(check_direction(rows, stats))
    checks.append(check_articles(rows, stats))
    checks.append(check_sequences(rows, stats))
    checks.append(check_numbers(rows, stats))
    checks.append(check_readers(rows, stats))
    if (args.tessdata / "ara.traineddata").exists():
        print("B6: OCR of sampled pages …")
        ocr_check, samples = await check_ocr(
            args.data_dir, rows, stats, args.ocr_pages, args.tessdata, args.text_dir
        )
        checks.append(ocr_check)
        write_spotcheck(out_dir / "spotcheck.html", samples, args.spotcheck)
    else:
        checks.append(Check("B6", "OCR cross-check", None, "no tessdata: run `make models` first"))

    with (out_dir / "issues.jsonl").open("w", encoding="utf-8") as f:
        for k, s in sorted(stats.items()):
            f.write(json.dumps({"key": k} | s, ensure_ascii=False) + "\n")
    report = render_report(checks, rows)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report.split("\n## ")[0])
    print(f"Full report: {out_dir / 'report.md'}")
    return 0 if all(c.passed is not False for c in checks) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

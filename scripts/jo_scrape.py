"""Download the Journal Officiel PDFs (French + Arabic editions) from joradp.dz.

    uv run python scripts/jo_scrape.py                     # everything, 2020 → 2026
    uv run python scripts/jo_scrape.py --years 2020 --limit 5 --editions F

Issues are numbered per year (``F2020001.pdf``, ``A2020001.pdf``, …) and the FTP folders can't
be listed (403), so each (edition, year) series is probed from 001 upward until
``--max-misses`` 404s in a row. Files go to ``data/pdf/{year}/`` and one line per issue goes to
``data/manifest.jsonl``. Resumable and idempotent: a file already on disk is never fetched
again, and its manifest line is reused when the sha256 still matches.

The issue date comes from page 1 ("Correspondant au 5 janvier 2020" / "الموافق 5 جانفي سنة
2020"), not from the file number. Issues dated outside 2020-01-01 → 2026-11-30 are kept on disk
with ``status = "out_of_window"`` so the build step skips them.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import xberg

from workbench.legal.dates import (
    AR_DATE,
    AR_MONTHS,
    FR_DATE,
    FR_MONTHS,
    fold_ar,
    fold_fr,
    make_date,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

BASE_URL = "https://www.joradp.dz/FTP"
EDITION_DIRS = {"F": "JO-FRANCAIS", "A": "JO-ARABE"}
WINDOW = (date(2020, 1, 1), date(2026, 11, 30))
USER_AGENT = "workbench-jo-scraper/1 (DevFest Algiers 2026 legal workbench; polite, resumable)"

# joradp.dz is shared by every team at the event: the brief and CLAUDE.md cap us at 4.
DEFAULT_CONCURRENCY = 4
# Issue numbers have no gaps in the samples checked; 5 misses in a row means the year is done.
DEFAULT_MAX_MISSES = 5
RETRIES = 4
TIMEOUT = httpx.Timeout(60.0, connect=20.0)
# Rewrite the manifest after this many new downloads, so a crash loses little.
CHECKPOINT_EVERY = 25

# --- issue date parsing (pure) -----------------------------------------------------------

_FR_DATE, _AR_DATE = FR_DATE, AR_DATE
_fold_fr, _fold_ar, _make_date = fold_fr, fold_ar, make_date


def _unreverse(line: str) -> str:
    """Undo visual-order extraction: reverse word order and each word's letters, not numbers.

    Some Arabic issues come out of the PDF text layer right-to-left as stored on the page
    ("م 2020 ةنس يفناج 5"). Reversing gives back "5 جانفي سنة 2020 م". Digit runs are put
    back in order, so a number glued to a word ("27قفاولما") survives too.
    """
    return re.sub(r"\d+", lambda m: m.group(0)[::-1], line[::-1])


def _make_date(year: str, month: int, day: str) -> date | None:
    try:
        return date(int(year), month, 1 if day in ("1er", "اول") else int(day))
    except ValueError:
        return None


def parse_issue_date(page1: str, edition: str) -> date | None:
    """Gregorian issue date from the text of an issue's first page, or None."""
    if edition == "F":
        for m in _FR_DATE.finditer(_fold_fr(page1)):
            if (month := FR_MONTHS.get(m.group(2))) and (d := _make_date(m[3], month, m[1])):
                return d
        return None
    for line in _fold_ar(page1).splitlines():
        for candidate in (line, _unreverse(line)):
            if m := _AR_DATE.search(candidate):
                if d := _make_date(m[3], AR_MONTHS[m[2]], m[1]):
                    return d
    return None


def in_window(d: date | None) -> bool:
    return d is not None and WINDOW[0] <= d <= WINDOW[1]


# --- paths and urls (pure) ---------------------------------------------------------------


def stem(edition: str, year: int, issue: int) -> str:
    return f"{edition}{year}{issue:03d}"


def issue_url(edition: str, year: int, issue: int) -> str:
    return f"{BASE_URL}/{EDITION_DIRS[edition]}/{year}/{stem(edition, year, issue)}.pdf"


def pdf_path(data_dir: Path, edition: str, year: int, issue: int) -> Path:
    return data_dir / "pdf" / str(year) / f"{stem(edition, year, issue)}.pdf"


# --- PDF inspection ----------------------------------------------------------------------

_PAGE1_CONFIG = xberg.ExtractionConfig(
    use_cache=False,
    disable_ocr=True,  # front pages have a text layer; OCR is the build step's job
    pages=xberg.PageConfig(extract_pages=True),
    pdf_options=xberg.PdfConfig(
        extract_images=False, extract_tables=False, extract_annotations=False
    ),
)


@dataclass(frozen=True)
class PdfInfo:
    pages: int
    issue_date: date | None


async def inspect_pdf(data: bytes, name: str, edition: str) -> PdfInfo:
    pages = xberg.pdf_page_count(data)
    request = xberg.ExtractInput(
        kind="bytes", bytes=data, mime_type="application/pdf", filename=name
    )
    result = await xberg.extract(request, _PAGE1_CONFIG)
    page1 = ""
    if result.results and result.results[0].pages:
        page1 = result.results[0].pages[0].content or ""
    return PdfInfo(pages=pages, issue_date=parse_issue_date(page1, edition))


# --- manifest ----------------------------------------------------------------------------


def load_manifest(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip())
    return {stem(r["edition"], r["year"], r["issue"]): r for r in rows}


def write_manifest(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    ordered = sorted(rows.values(), key=lambda r: (r["edition"], r["year"], r["issue"]))
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered), encoding="utf-8"
    )
    os.replace(tmp, path)


def manifest_row(
    edition: str,
    year: int,
    issue: int,
    *,
    data: bytes | None,
    info: PdfInfo | None,
    downloaded_at: str | None,
    status: str | None = None,
    error: str | None = None,
) -> dict:
    if status is None:
        if info is None or info.issue_date is None:
            status = "no_date"
        else:
            status = "ok" if in_window(info.issue_date) else "out_of_window"
    row = {
        "edition": edition,
        "year": year,
        "issue": issue,
        "url": issue_url(edition, year, issue),
        "sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
        "bytes": len(data) if data is not None else None,
        "pages": info.pages if info else None,
        "issue_date": info.issue_date.isoformat() if info and info.issue_date else None,
        "downloaded_at": downloaded_at,
        "status": status,
    }
    if error:
        row["error"] = error
    return row


# --- downloading -------------------------------------------------------------------------


class NotFound(Exception):
    pass


class Scraper:
    def __init__(
        self,
        client: httpx.AsyncClient,
        data_dir: Path,
        manifest: dict[str, dict],
        concurrency: int,
        max_misses: int,
        limit: int | None,
    ):
        self.client = client
        self.data_dir = data_dir
        self.manifest = manifest
        self.sem = asyncio.Semaphore(concurrency)
        self.max_misses = max_misses
        self.limit = limit
        self.new_downloads = 0
        self.manifest_path = data_dir / "manifest.jsonl"

    async def fetch(self, url: str) -> bytes:
        for attempt in range(RETRIES):
            try:
                async with self.sem:
                    resp = await self.client.get(url)
                if resp.status_code == 404:
                    raise NotFound(url)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                if not resp.content.startswith(b"%PDF"):
                    raise ValueError("response is not a PDF")
                return resp.content
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                if attempt == RETRIES - 1:
                    raise
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status < 500 and status != 429:
                    raise
                await asyncio.sleep(2**attempt + random.random())
        raise AssertionError("unreachable")

    async def local_row(self, edition: str, year: int, issue: int, path: Path) -> dict:
        data = path.read_bytes()
        key = stem(edition, year, issue)
        prev = self.manifest.get(key)
        sha = hashlib.sha256(data).hexdigest()
        if prev and prev.get("sha256") == sha and prev.get("status") != "no_date":
            return prev
        info = await inspect_pdf(data, path.name, edition)
        mtime = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")
        return manifest_row(edition, year, issue, data=data, info=info, downloaded_at=mtime)

    async def download(self, edition: str, year: int, issue: int, path: Path) -> dict:
        data = await self.fetch(issue_url(edition, year, issue))
        try:
            info = await inspect_pdf(data, path.name, edition)
        except Exception as exc:  # xberg boundary: a truncated or corrupt PDF
            return manifest_row(
                edition, year, issue, data=None, info=None, downloaded_at=None,
                status="failed", error=f"unreadable PDF: {str(exc).splitlines()[0][:200]}",
            )  # fmt: skip
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pdf.part")
        tmp.write_bytes(data)
        os.replace(tmp, path)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        return manifest_row(edition, year, issue, data=data, info=info, downloaded_at=now)

    async def series(self, edition: str, year: int) -> None:
        misses, issue, seen = 0, 0, 0
        while misses < self.max_misses and (self.limit is None or seen < self.limit):
            issue += 1
            key = stem(edition, year, issue)
            path = pdf_path(self.data_dir, edition, year, issue)
            try:
                if path.exists():
                    row = await self.local_row(edition, year, issue, path)
                else:
                    row = await self.download(edition, year, issue, path)
                    self.new_downloads += 1
                    print(f"  {key}  {row['status']:<13} {row['issue_date']}  {row['pages']}p")
                    if self.new_downloads % CHECKPOINT_EVERY == 0:
                        write_manifest(self.manifest_path, self.manifest)
            except NotFound:
                misses += 1
                self.manifest.pop(key, None)  # a stale "failed" row for a number that's gone
                continue
            except Exception as exc:  # keep going; the row records what failed
                row = manifest_row(
                    edition, year, issue, data=None, info=None, downloaded_at=None,
                    status="failed", error=f"{type(exc).__name__}: {exc}"[:300],
                )  # fmt: skip
                print(f"  {key}  failed        {row['error']}", file=sys.stderr)
            misses = 0
            seen += 1
            self.manifest[key] = row


def summarize(rows: dict[str, dict]) -> str:
    counts: dict[tuple[int, str], dict[str, int]] = {}
    for r in rows.values():
        c = counts.setdefault((r["year"], r["edition"]), {})
        c[r["status"]] = c.get(r["status"], 0) + 1
    lines = ["year  ed  " + "  ".join(f"{s:>13}" for s in _STATUSES)]
    for (year, ed), c in sorted(counts.items()):
        lines.append(f"{year}  {ed}   " + "  ".join(f"{c.get(s, 0):>13}" for s in _STATUSES))
    return "\n".join(lines)


_STATUSES = ("ok", "out_of_window", "no_date", "failed")


def parse_years(spec: str) -> list[int]:
    if "-" in spec:
        start, end = (int(x) for x in spec.split("-", 1))
        return list(range(start, end + 1))
    return [int(y) for y in spec.split(",")]


async def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up live in a redirected log
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--years", default="2020-2026", help="e.g. 2020-2026 or 2020,2021")
    ap.add_argument("--editions", default="F,A", help="F, A or F,A")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    ap.add_argument("--max-misses", type=int, default=DEFAULT_MAX_MISSES)
    ap.add_argument("--limit", type=int, default=None, help="max issues per series (testing)")
    args = ap.parse_args()
    if args.concurrency > DEFAULT_CONCURRENCY:
        ap.error(f"--concurrency above {DEFAULT_CONCURRENCY} is not allowed on joradp.dz")

    editions = [e.strip().upper() for e in args.editions.split(",")]
    manifest_path = args.data_dir / "manifest.jsonl"
    manifest = load_manifest(manifest_path)
    headers = {"User-Agent": USER_AGENT}
    async with httpx.AsyncClient(timeout=TIMEOUT, headers=headers, follow_redirects=True) as c:
        scraper = Scraper(c, args.data_dir, manifest, args.concurrency, args.max_misses, args.limit)
        try:
            await asyncio.gather(
                *(scraper.series(e, y) for e in editions for y in parse_years(args.years))
            )
        finally:
            write_manifest(manifest_path, manifest)

    print(f"\n{scraper.new_downloads} new file(s). Manifest: {manifest_path}")
    print(summarize(manifest))
    return 0 if all(r["status"] != "failed" for r in manifest.values()) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

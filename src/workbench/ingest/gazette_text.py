"""Page text of a Journal Officiel PDF, as printed, plus checks that a reading is sound.

The Arabic issues come from two typesetting chains and library readers fail on both, in
opposite ways:

- 2020 → early 2024 (QuarkXPress + Acrobat Distiller 6, Mac): glyphs are stored in visual order.
  xberg returns them reversed, with ligatures (لم, لا) left in logical order, so the text can't
  be un-reversed afterwards. PDFium's own text reorders them but runs columns together and
  breaks words around kashida.
- 2024 → (the printer's newer chain, producer "SGG"): logical order. xberg reads it, PDFium
  reverses it.

``read_gazette`` therefore uses ``gazette_layout``, which rebuilds reading order from glyph
positions and reads both chains and both editions the same way. ``xberg_pages`` stays as an
independent second reading for the verifier; ``score`` counts forward Arabic marker words so a
reversed reading is caught.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import io
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium
import xberg

from workbench.ingest.gazette_layout import layout_pages_with_sparse

_DEFAULT_TESSDATA = Path(__file__).resolve().parents[3] / "models" / "tessdata"
_OCR_DPI = 200
_OCR_MIN_GAIN = 40

_XBERG_CONFIG = xberg.ExtractionConfig(
    use_cache=False,
    disable_ocr=True,  # the gazettes have a text layer; OCR is a separate, explicit step
    pages=xberg.PageConfig(extract_pages=True),
    pdf_options=xberg.PdfConfig(
        extract_images=False, extract_tables=False, extract_annotations=False
    ),
)

# Words on nearly every Arabic gazette page. Spelled forward only in a correct reading.
_AR_MARKERS = re.compile(r"(?<!\w)(?:المادة|الموافق|المرسوم|الجمهورية|المؤرخ|الجزائر)(?!\w)")
# A reading must find at least this many markers per 10k letters to count as forward.
_MIN_MARKERS_PER_10K = 5

_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_INVISIBLES = re.compile("[‎‏‪-‮⁦-⁩ـ￾﻿]")
_ARABIC_MARKS = re.compile("[ً-ٰٟ]")
_ALEF = str.maketrans("أإآٱ", "اااا")


def fold(text: str) -> str:
    """Matching form only (never stored): NFKC, ASCII digits, no bidi marks, tatweel, harakat."""
    text = unicodedata.normalize("NFKC", text).translate(_ARABIC_INDIC)
    text = _ARABIC_MARKS.sub("", _INVISIBLES.sub("", text))
    return text.translate(_ALEF)


@dataclass(frozen=True)
class Reading:
    extractor: str  # "layout" | "xberg"
    pages: list[str]
    markers: int  # forward Arabic marker words found (0 for French)
    letters: int
    ocr_pages: tuple[int, ...] = ()  # 1-based page numbers recovered via OCR fallback

    @property
    def forward(self) -> bool:
        return self.markers * 10_000 >= _MIN_MARKERS_PER_10K * max(1, self.letters)


def score(extractor: str, pages: list[str], ocr_pages: tuple[int, ...] = ()) -> Reading:
    folded = fold("\n".join(pages))
    letters = sum(c.isalpha() for c in folded)
    return Reading(extractor, pages, len(_AR_MARKERS.findall(folded)), letters, ocr_pages)


async def xberg_pages(data: bytes) -> list[str]:
    request = xberg.ExtractInput(
        kind="bytes", bytes=data, mime_type="application/pdf", filename="issue.pdf"
    )
    result = await xberg.extract(request, _XBERG_CONFIG)
    if not result.results:
        return []
    return [page.content or "" for page in result.results[0].pages or []]


async def _ocr_png(png: bytes, lang: str, tessdata: Path) -> str:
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
    return (result.results[0].content or "").strip() if result.results else ""


def _ocr_sparse_pages(
    data: bytes, pages: list[str], sparse_indices: list[int], edition: str, tessdata: Path
) -> tuple[int, ...]:
    """Run Tesseract OCR on sparse image-backed pages when traineddata is present."""
    lang = "fra" if edition == "F" else "ara"
    if not sparse_indices or not (tessdata / f"{lang}.traineddata").is_file():
        return ()
    doc = pdfium.PdfDocument(data)
    recovered: list[int] = []
    try:
        for pg_no in sparse_indices:
            image = doc[pg_no - 1].render(scale=_OCR_DPI / 72).to_pil()
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            ocr_text = asyncio.run(_ocr_png(buf.getvalue(), lang, tessdata))
            existing = pages[pg_no - 1].strip()
            if len(ocr_text) >= len(existing) + _OCR_MIN_GAIN:
                # Preserve any running header already read cleanly, then append OCR body.
                paras = existing.split("\n\n") if existing else []
                if paras and re.search(r"JOURNAL OFFICIEL|الجريدة الرسمية", fold(paras[0])):
                    pages[pg_no - 1] = paras[0] + "\n\n" + ocr_text
                else:
                    pages[pg_no - 1] = ocr_text
                recovered.append(pg_no)
    finally:
        doc.close()
    return tuple(recovered)


def read_gazette(data: bytes, edition: str, *, tessdata: Path = _DEFAULT_TESSDATA) -> Reading:
    """The layout-aware reading of an issue (sync, so it can run in a process pool)."""
    pages, sparse = layout_pages_with_sparse(data, rtl=edition == "A")
    ocr_pages = _ocr_sparse_pages(data, pages, sparse, edition, tessdata)
    return score("layout", pages, ocr_pages)


# Bump when gazette_layout's output changes: cached readings of an older version are redone.
EXTRACTOR_VERSION = 5  # 5: zones without a gutter retried at smaller gaps (annex under columns)


def cached_reading(pdf: Path, edition: str, cache_dir: Path) -> Reading:
    """``read_gazette`` for a file on disk, cached under ``cache_dir/{stem}.json.gz``.

    The cache entry records the PDF's sha256 and ``EXTRACTOR_VERSION``; if either differs the
    issue is read again. Reading all 1,240 issues takes ~40 min on 4 cores, a cached load ms.
    """
    data = pdf.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    path = cache_dir / f"{pdf.stem}.json.gz"
    if path.exists():
        try:
            entry = json.loads(gzip.decompress(path.read_bytes()))
            if entry["sha256"] == sha and entry["version"] == EXTRACTOR_VERSION:
                return score("layout", entry["pages"], tuple(entry.get("ocr_pages", ())))
        except (OSError, ValueError, KeyError):
            pass  # unreadable cache entry: read the PDF again
    reading = read_gazette(data, edition)
    entry = {
        "sha256": sha,
        "version": EXTRACTOR_VERSION,
        "edition": edition,
        "pages": reading.pages,
        "ocr_pages": list(reading.ocr_pages),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(entry, ensure_ascii=False).encode(), 6))
    os.replace(tmp, path)
    return reading

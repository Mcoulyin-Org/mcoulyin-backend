"""Extract a gazette PDF's text and check it, the way jo_verify checks the collection.

    uv run python scripts/jo_text.py some/F2026084.pdf
    uv run python scripts/jo_text.py F2026084.pdf A2026084.pdf          # a French/Arabic pair
    uv run python scripts/jo_text.py issue.pdf --edition A --ocr 3      # + OCR of 3 pages

For trying the extractor on files it was not tuned on. The edition comes from the file name
(F…/A…) or --edition. Writes the text to data/parsed/<stem>.txt (pages separated by form feeds)
and prints:

- per file: pages, near-empty pages, direction (Arabic), article headings and how often their
  numbers break the 1, 2, 3 … order, text numbers ("n° 08-416" / "رقم 08-416");
- for a pair: Arabic/French heading ratio, article sequence match, text numbers found in both
  (the B2-B4 proofs of jo_verify);
- with --ocr N: trigram F1 between the text and an OCR of N sampled pages (B6).
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import random
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

from workbench.ingest.gazette_text import fold, read_gazette

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("jo_verify", ROOT / "scripts" / "jo_verify.py")
verify = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = verify
_spec.loader.exec_module(verify)


def edition_of(path: Path, forced: str | None) -> str:
    if forced:
        return forced
    letter = path.name[:1].upper()
    if letter not in ("F", "A"):
        sys.exit(f"{path.name}: can't tell the edition from the name, pass --edition F or A")
    return letter


def analyse(path: Path, edition: str, out_dir: Path) -> dict:
    t0 = time.time()
    reading = read_gazette(path.read_bytes(), edition)
    seconds = time.time() - t0
    text = fold("\n".join(reading.pages))
    if edition == "F":
        found = verify.FR_ARTICLE.findall(text)
        numbers = {f"{a}-{int(b)}" for a, b in verify.FR_NUMBER.findall(text)}
    else:
        found = verify.AR_ARTICLE.findall(text)
        numbers = {f"{a}-{int(b)}" for a, b in verify.AR_NUMBER.findall(text)}
    articles = [verify._article_key(n, sfx) for n, sfx in found]
    breaks, transitions = verify.sequence_breaks(articles)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}.txt"
    out.write_text("\f\n".join(reading.pages), encoding="utf-8")
    empty = [n for n, p in enumerate(reading.pages, 1) if len(p.strip()) < 200]
    print(f"\n{path.name} ({'Arabic' if edition == 'A' else 'French'})")
    print(f"  pages            {len(reading.pages)} ({seconds:.1f}s, text in {out})")
    print(f"  near-empty pages {empty or 'none'}")
    if edition == "A":
        verdict = "forward" if reading.forward else "NOT FORWARD (reversed or garbled)"
        print(f"  direction        {verdict} ({reading.markers} marker words)")
    print(f"  article headings {len(articles)}, order breaks {breaks}/{transitions}")
    print(f"  first headings   {articles[:15]}")
    print(f"  text numbers     {len(numbers)}")
    return {"reading": reading, "articles": articles, "numbers": numbers, "path": path}


def compare(fr: dict, ar: dict) -> None:
    nf, na = len(fr["articles"]), len(ar["articles"])
    match = SequenceMatcher(None, fr["articles"], ar["articles"], autojunk=False).ratio()
    both = fr["numbers"] & ar["numbers"]
    print("\nFrench/Arabic pair")
    print(f"  headings         AR/FR {na}/{nf} ({na / max(1, nf):.1%})")
    print(f"  article sequence {match:.1%} identical")
    print(
        f"  text numbers     {len(both)}/{len(fr['numbers'])} French numbers found in Arabic "
        f"({len(both) / max(1, len(fr['numbers'])):.1%})"
    )
    missing = sorted(fr["numbers"] - ar["numbers"])[:10]
    if missing:
        print(f"  not in Arabic    {missing}")


async def ocr_check(item: dict, edition: str, pages: int, tessdata: Path) -> None:
    text_pages = [
        n for n, p in enumerate(item["reading"].pages, 1) if len(p.strip()) >= 200
    ]  # fmt: skip
    picks = sorted(random.Random(verify.SEED).sample(text_pages, min(pages, len(text_pages))))
    lang = "fra" if edition == "F" else "ara"
    for n in picks:
        png = verify.render_png(item["path"], n, verify.OCR_DPI)
        ocr = await verify.ocr_png(png, lang, tessdata)
        f1 = verify.trigram_f1(ocr, item["reading"].pages[n - 1])
        bar = verify.MIN_OCR_F1[edition]
        print(f"  OCR page {n:<4}    F1 {f1:.2f} ({'ok' if f1 >= bar else 'LOW'}, bar {bar})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pdfs", nargs="+", type=Path, help="one PDF, or a French and Arabic pair")
    ap.add_argument("--edition", choices=("F", "A"), help="when the file name doesn't say")
    ap.add_argument("--ocr", type=int, default=0, help="OCR-compare this many pages per file")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "parsed")
    ap.add_argument("--tessdata", type=Path, default=ROOT / "models" / "tessdata")
    args = ap.parse_args()
    if len(args.pdfs) > 2:
        ap.error("give one PDF or a French/Arabic pair")

    results = {}
    for path in args.pdfs:
        edition = edition_of(path, args.edition if len(args.pdfs) == 1 else None)
        results[edition] = analyse(path, edition, args.out_dir)
        if args.ocr:
            asyncio.run(ocr_check(results[edition], edition, args.ocr, args.tessdata))
    if len(results) == 2:
        compare(results["F"], results["A"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Build the passages: gazette PDFs → text (cached) → texts → articles → parts (PRD FR-2).

    uv run python scripts/jo_build.py                   # every in-window issue, both editions
    uv run python scripts/jo_build.py --sample 20       # 20 issue pairs spread over the years

Writes ``data/passages/{F|A}{YYYY}{NNN}.jsonl`` (one ``Passage`` per line, validated against
``workbench.legal.models``) and ``data/passages/build_report.md``. With ``--sample N`` it also
writes ``data/fixtures/passages_{N}.jsonl`` (PRD H2: the fixture the other slices start from).

Each passage is one article (or one part of a long one), a text's preamble, an annex, or the
body of a text without articles. ``embed_text`` is the text's heading, its ministry banner and
its Titre/Chapitre/Section path, then the passage ("header first"); ``text`` is the passage as
printed. ``twin_id`` links the same piece in the other edition (same text_key and article).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from workbench.ingest import legal_chunk as lc
from workbench.ingest.gazette_text import cached_reading
from workbench.ingest.tokens import HFTokenCounter
from workbench.legal.models import Passage, joradp_url, make_passage_id

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("jo_scrape", ROOT / "scripts" / "jo_scrape.py")
jo = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = jo
_spec.loader.exec_module(jo)

LANGUAGE = {"F": "fr", "A": "ar"}
PIECE_LABELS = {
    "fr": {"pre": "Préambule", "annex": "Annexe {n}", "body": "Texte"},
    "ar": {"pre": "الديباجة", "annex": "الملحق {n}", "body": "النص"},
}

_counter: HFTokenCounter | None = None


def _count(text: str) -> int:
    assert _counter is not None
    return _counter.count(text)


def _init_worker(tokenizer: str) -> None:
    global _counter
    _counter = HFTokenCounter(Path(tokenizer))


# Maximum total tokens for embed_text (dense encoder & reranker truncate at 512).
MAX_EMBED_TOKENS = 500
MAX_LEAD_CHARS = 120


def _header_lines(text: lc.Text, piece: lc.Piece) -> list[str]:
    header = [text.title]
    if text.banner:
        header.append(text.banner)
    if piece.section_path:
        header.append(" > ".join(piece.section_path))
    return header


def _lead_line(lines: list[lc.Line]) -> str:
    first = next((ln.text.strip() for ln in lines if ln.text.strip()), "")
    if len(first) > MAX_LEAD_CHARS:
        return first[:MAX_LEAD_CHARS].rsplit(" ", 1)[0]
    return first


def build_edition(row: dict, data_dir: str, text_dir: str) -> tuple[list[dict], dict]:
    """Passages (as dicts, twin_id unset) and stats for one issue of one edition."""
    edition, year, issue = row["edition"], row["year"], row["issue"]
    language = LANGUAGE[edition]
    pdf = jo.pdf_path(Path(data_dir), edition, year, issue)
    reading = cached_reading(pdf, edition, Path(text_dir))
    ocr_pages = set(reading.ocr_pages)
    parsed = lc.chunk_issue(reading.pages, language)
    som_matched, som_total = lc.sommaire_match(parsed.sommaire, parsed.texts)
    passages: list[dict] = []
    errors: list[str] = []
    stats = Counter(
        texts=len(parsed.texts),
        sommaire_lines=len(parsed.sommaire),
        sommaire_entries=som_total,
        sommaire_matched=som_matched,
        ocr_pages=len(ocr_pages),
    )
    for text, (text_key, duplicate) in zip(
        parsed.texts, lc.text_keys(parsed.texts, language), strict=True
    ):
        stats["unknown_date_keys"] += "00000000" in text_key
        stats["texts_with_articles"] += any(p.kind == "article" for p in text.pieces)
        seen: dict[str, lc.Piece] = {}
        pieces: list[lc.Piece] = []
        for piece in text.pieces:
            key = lc.piece_key(piece)
            if key in seen:  # a repeated article number: continuation, keep IDs unique
                seen[key].lines.extend(piece.lines)
                stats["merged_repeats"] += 1
                continue
            seen[key] = piece
            pieces.append(piece)
        for piece in pieces:
            header = _header_lines(text, piece)
            lead = _lead_line(piece.lines)
            # Budget body tokens so header (+ lead on continuation parts) + body stays <= 512.
            header_tok = _count("\n".join([*header, lead] if lead else header))
            body_budget = min(lc.MAX_PART_TOKENS, max(80, MAX_EMBED_TOKENS - header_tok))
            parts = lc.split_lines(piece.lines, _count, max_tokens=body_budget)
            for part_no, lines in enumerate(parts):
                body = lc.lines_text(lines)
                if not body:
                    continue
                part_header = [*header, lead] if part_no > 0 and lead else header
                p = _passage(
                    row,
                    text,
                    text_key,
                    duplicate,
                    piece,
                    part_no,
                    len(parts),
                    lines,
                    part_header,
                    ocr_pages,
                )
                passages.append(p)
                stats["passages"] += 1
                stats[f"kind_{piece.kind}"] += 1
                if p["extraction"] == "ocr":
                    stats["ocr_passages"] += 1
                if _count(p["embed_text"]) > 512:
                    stats["embed_gt_512"] += 1
    valid = []
    for p in passages:
        try:
            valid.append(Passage(**p).model_dump(mode="json"))
        except ValidationError as exc:
            errors.append(f"{p['passage_id']}: {exc.errors()[0]['msg']}")
    stats["invalid"] = len(errors)
    return valid, {"stats": dict(stats), "errors": errors[:20]}


def _passage(
    row, text, text_key, duplicate, piece, part_no, part_count, lines, header, ocr_pages
) -> dict:
    edition, year, issue = row["edition"], row["year"], row["issue"]
    language = LANGUAGE[edition]
    key = lc.piece_key(piece)
    body = lc.lines_text(lines)
    if piece.kind == "article":
        label = piece.label
    else:
        label = PIECE_LABELS[language][piece.kind].format(n=piece.index)
    pages = [ln.page for ln in lines]
    extraction = "ocr" if any(pg in ocr_pages for pg in pages) else "text"
    return {
        "passage_id": make_passage_id(edition, year, issue, text_key, key, part_no, duplicate),
        "text": body,
        "embed_text": "\n".join([*header, body]),
        "language": language,
        "edition": edition,
        "issue_year": year,
        "issue_number": issue,
        "issue_date": row["issue_date"],
        "text_type": text.text_type,
        "text_number": text.number,
        "text_date": text.text_date.isoformat() if isinstance(text.text_date, date) else None,
        "text_key": text_key,
        "text_title": text.title,
        "citation_text": lc.citation_text(text, language),
        "article": piece.article if piece.kind == "article" else None,
        "article_label": label,
        "part": part_no,
        "part_count": part_count,
        "section_path": list(piece.section_path),
        "page_start": min(pages),
        "page_end": max(pages),
        "pdf_file": f"{jo.stem(edition, year, issue)}.pdf",
        "source_url": joradp_url(edition, year, issue, min(pages)),
        "pdf_sha256": row["sha256"],
        "amends": text.amends,
        "twin_id": None,
        "extraction": extraction,
        "token_count": _count(body),
        "chunker_version": lc.CHUNKER_VERSION,
    }


def link_twins(fr: list[dict], ar: list[dict]) -> int:
    """Set twin_id on pieces present in both editions (same text_key, piece, part).

    Parts can differ (Arabic and French split at different lengths): then part 0 of the other
    edition's piece is the twin.
    """

    def index(passages: list[dict]) -> dict[tuple, dict]:
        return {_twin_key(p["passage_id"]): p for p in passages}

    fi, ai = index(fr), index(ar)
    linked = 0
    for k, p in fi.items():
        other = ai.get(k) or ai.get((*k[:2], "0"))
        if other:
            p["twin_id"] = other["passage_id"]
            linked += 1
    for k, p in ai.items():
        other = fi.get(k) or fi.get((*k[:2], "0"))
        if other:
            p["twin_id"] = other["passage_id"]
    return linked


def _twin_key(passage_id: str) -> tuple[str, str, str]:
    _, text_key, piece, part = passage_id.split(".")
    return text_key, piece, part


def pick_sample(rows: list[dict], n: int) -> list[tuple[int, int]]:
    """n issue pairs spread evenly over the years, fixed seed."""
    by_year: dict[int, list[int]] = {}
    for r in rows:
        if r["edition"] == "F":
            by_year.setdefault(r["year"], []).append(r["issue"])
    rng = random.Random(20261210)
    years = sorted(by_year)
    picks = []
    for i in range(n):
        year = years[i % len(years)]
        choices = [x for x in by_year[year] if (year, x) not in picks]
        picks.append((year, rng.choice(choices)))
    return sorted(picks)


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=jo.DATA_DIR)
    ap.add_argument("--sample", type=int, default=0, help="only N issue pairs (fixture)")
    ap.add_argument("--years", default=None, help="year filter, e.g. 2020-2026 or 2020,2024")
    ap.add_argument(
        "--issues",
        default=None,
        help="comma-separated YYYYNNN issue pairs, e.g. 2020001,2021001,2024001",
    )
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument(
        "--tokenizer", type=Path, default=ROOT / "models" / "chunk-tokenizer" / "tokenizer.json"
    )
    args = ap.parse_args()
    if not args.tokenizer.exists():
        sys.exit(
            f"no tokenizer at {args.tokenizer}: uv run python scripts/download_models.py "
            f"--only tokenizer --dest {args.tokenizer.parent}"
        )
    manifest = jo.load_manifest(args.data_dir / "manifest.jsonl")
    rows = [r for r in manifest.values() if r["status"] == "ok"]
    if args.years:
        year_set = set(jo.parse_years(args.years))
        rows = [r for r in rows if r["year"] in year_set]
    pairs = {(r["year"], r["issue"]) for r in rows}
    if args.issues:
        wanted = {
            (int(tok[:4]), int(tok[4:]))
            for tok in (t.strip() for t in args.issues.split(","))
            if tok
        }
        pairs &= wanted
    elif args.sample:
        pairs = set(pick_sample(rows, args.sample))
    todo = sorted(
        (r for r in rows if (r["year"], r["issue"]) in pairs),
        key=lambda r: (r["year"], r["issue"], r["edition"]),
    )
    out_dir = args.data_dir / "passages"
    out_dir.mkdir(parents=True, exist_ok=True)
    text_dir = args.data_dir / "text"

    t0 = time.time()
    results: dict[str, tuple[list[dict], dict]] = {}
    with ProcessPoolExecutor(
        args.workers, initializer=_init_worker, initargs=(str(args.tokenizer),)
    ) as pool:
        futures = {
            pool.submit(build_edition, r, str(args.data_dir), str(text_dir)): r for r in todo
        }
        for i, fut in enumerate(as_completed(futures), 1):
            r = futures[fut]
            results[jo.stem(r["edition"], r["year"], r["issue"])] = fut.result()
            if i % 50 == 0 or i == len(todo):
                print(f"  built {i}/{len(todo)} issues ({time.time() - t0:.0f}s)")

    totals: Counter = Counter()
    pair_stats: Counter = Counter()
    errors: list[str] = []
    for year, issue in sorted(pairs):
        fr = results.get(jo.stem("F", year, issue))
        ar = results.get(jo.stem("A", year, issue))
        if fr and ar:
            linked = link_twins(fr[0], ar[0])
            pair_stats["fr_passages"] += len(fr[0])
            pair_stats["fr_linked"] += linked
            fk = {p["text_key"] for p in fr[0]}
            ak = {p["text_key"] for p in ar[0]}
            pair_stats["texts_both"] += len(fk & ak)
            pair_stats["texts_any"] += len(fk | ak)
    for stem, (passages, info) in sorted(results.items()):
        totals.update({f"{stem[0]}_{k}": v for k, v in info["stats"].items()})
        errors += [f"{stem}: {e}" for e in info["errors"]]
        path = out_dir / f"{stem}.jsonl"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in passages), encoding="utf-8"
        )
        os.replace(tmp, path)
    ids = [p["passage_id"] for passages, _ in results.values() for p in passages]
    duplicates = len(ids) - len(set(ids))

    if args.sample:
        fixture = args.data_dir / "fixtures" / f"passages_{args.sample}.jsonl"
        fixture.parent.mkdir(parents=True, exist_ok=True)
        with fixture.open("w", encoding="utf-8") as f:
            for stem in sorted(results):
                for p in results[stem][0]:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"fixture: {fixture}")

    report = render_report(totals, pair_stats, errors, duplicates, len(pairs), time.time() - t0)
    (out_dir / "build_report.md").write_text(report, encoding="utf-8")
    print(report)
    return 0 if not errors and not duplicates else 1


def render_report(totals, pair_stats, errors, duplicates, n_pairs, seconds) -> str:
    def pct(a, b):
        return f"{a / max(1, b):.1%}"

    lines = [
        "# Passage build",
        "",
        f"{n_pairs} issue pairs, chunker v{lc.CHUNKER_VERSION}, {seconds:.0f}s.",
        "",
        "| | French | Arabic |",
        "|---|---|---|",
    ]
    for label, key in [
        ("texts", "texts"),
        ("texts with articles", "texts_with_articles"),
        ("passages", "passages"),
        ("article passages", "kind_article"),
        ("preamble passages", "kind_pre"),
        ("annex passages", "kind_annex"),
        ("body passages (no articles)", "kind_body"),
        ("repeated article numbers merged", "merged_repeats"),
        ("unnumbered texts without a date", "unknown_date_keys"),
        ("OCR pages recovered", "ocr_pages"),
        ("OCR passages", "ocr_passages"),
        ("passages with embed_text > 512 tokens", "embed_gt_512"),
        ("invalid passages", "invalid"),
    ]:
        lines.append(f"| {label} | {totals[f'F_{key}']} | {totals[f'A_{key}']} |")
    f_som_m, f_som_t = totals["F_sommaire_matched"], totals["F_sommaire_entries"]
    a_som_m, a_som_t = totals["A_sommaire_matched"], totals["A_sommaire_entries"]
    lines += [
        "",
        f"- sommaire cross-check (±1 page): FR {f_som_m}/{f_som_t} ({pct(f_som_m, f_som_t)}), "
        f"AR {a_som_m}/{a_som_t} ({pct(a_som_m, a_som_t)})",
        f"- texts found in both editions (same text_key): {pair_stats['texts_both']}/"
        f"{pair_stats['texts_any']} ({pct(pair_stats['texts_both'], pair_stats['texts_any'])})",
        f"- French passages with an Arabic twin: {pair_stats['fr_linked']}/"
        f"{pair_stats['fr_passages']} ({pct(pair_stats['fr_linked'], pair_stats['fr_passages'])})",
        f"- duplicate passage IDs: {duplicates}",
    ]
    if errors:
        lines += ["", "## Validation errors", ""] + [f"- {e}" for e in errors[:50]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.exit(main())

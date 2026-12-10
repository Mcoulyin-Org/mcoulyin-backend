"""A user's document (a check task's ``files/…`` PDF or Word file) as numbered clauses.

Reading reuses the ingest preprocessing (magic-byte sniffing, xberg, OCR for pages without a
text layer). Splitting is plain text work: a clause starts at an article, clause or numbered
heading line ("Article 3", "Art. 3", "3.", "III -", "المادة 3", "البند الثالث"), else at a
paragraph. Clauses are what the check step quotes and points at (C1, C2, …).
"""

import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from workbench.ingest.preprocess import preprocess_file

MAX_CLAUSE_CHARS = 1500  # a clause longer than this is cut (its start stays quotable)
MAX_DOCUMENT_CHARS = 24_000  # beyond this, later clauses are left out and the trace says so

Page = tuple[int | None, str]  # (1-based page or None, text)
Reader = Callable[[Path], Awaitable[list[Page]]]

_HEADING = re.compile(
    r"""^\s*(?:\*\*|__)?\s*(?:  # a Markdown bold heading, "**Article 1 : …**", counts too
        (?:article|art\.?|clause|chapitre|titre|section)\s+(?:\d+|[ivxlc]+|1er|premier)\b
      | \d{1,3}\s*[.)\-–]\s+\S
      | [IVXLC]{1,6}\s*[.)\-–]\s+\S
      | (?:المادة|مادة|البند|الفصل|الباب)\s+\S+
      | \#{1,6}\s+\S
    )""",
    re.IGNORECASE | re.VERBOSE,
)


@dataclass(frozen=True)
class Clause:
    id: str  # "C1"
    title: str  # its first line, at most 100 chars
    text: str
    page: int | None


async def read_document(path: Path) -> list[Page]:
    """Text of a PDF/DOCX/text file, page by page (OCR where a page has no text layer)."""
    parsed = await preprocess_file(path.read_bytes(), path.name)
    pages: dict[int | None, list[str]] = {}
    for section in parsed.sections:
        pages.setdefault(section.page, []).append(section.text)
    return [(page, "\n\n".join(texts)) for page, texts in pages.items()]


def split_clauses(pages: Sequence[Page]) -> tuple[list[Clause], bool]:
    """Numbered clauses, and whether the document was cut at ``MAX_DOCUMENT_CHARS``."""
    lines = [(page, line.rstrip()) for page, text in pages for line in text.splitlines()]
    by_heading = any(_HEADING.match(line) for _, line in lines)
    blocks: list[tuple[int | None, list[str]]] = []
    for page, line in lines:
        starts = _HEADING.match(line) if by_heading else not line.strip()
        if not blocks or (starts and blocks[-1][1]):
            blocks.append((page, []))
        if line.strip():
            blocks[-1][1].append(line.strip())
    clauses: list[Clause] = []
    total = 0
    for page, block in blocks:
        if not block:
            continue
        text = "\n".join(block)[:MAX_CLAUSE_CHARS]
        if total + len(text) > MAX_DOCUMENT_CHARS and clauses:
            return clauses, True
        total += len(text)
        clauses.append(Clause(f"C{len(clauses) + 1}", block[0][:100], text, page))
    return clauses, False


def _fold(text: str) -> str:
    return " ".join(text.split()).casefold()


def find_quote(quote: str, clauses: Sequence[Clause]) -> Clause | None:
    """The clause that contains ``quote`` (whitespace and case folded), if any."""
    folded = _fold(quote)
    if len(folded) < 8:
        return None
    return next((c for c in clauses if folded in _fold(c.text)), None)

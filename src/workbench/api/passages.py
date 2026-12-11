"""The proof behind a citation (PRD FR-9): a passage by its ID, and the gazette PDF it comes from.

- ``GET /api/v1/passages/{passage_id}``: the passage, its whole article, its twin in the other
  edition, and where to open the gazette page. The permalink the jury can ask for.
- ``GET /api/v1/gazette/{pdf_file}``: our copy of an issue (``F2020001.pdf``), served inline.
  ``pdf_url`` in the passage already carries ``#page=N``. When we hold no copy of the issue, it
  is fetched once from joradp.dz into ``GAZETTE_PDF_DIR`` and served from there: joradp.dz
  forbids framing (``frame-ancestors 'self'``), so the UI's page viewer can only show our copy.
  If that fetch fails, it redirects to the official PDF (which still opens in a new tab); the
  browser keeps ``#page=N`` across the redirect.

Both are public reads of published gazette text: no API key, no LLM call.
"""

import asyncio
import re
from pathlib import Path
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse, RedirectResponse

from workbench.agent.deps import configured
from workbench.legal.models import PASSAGE_ID_RE, Passage, joradp_url

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/api/v1", tags=["passages"])

# joradp.dz: at most 4 concurrent requests (CLAUDE.md), one download per issue at a time
_FETCH_SLOTS = asyncio.Semaphore(4)
_FETCH_LOCKS: dict[str, asyncio.Lock] = {}
_FETCH_TIMEOUT_S = 60.0
_MAX_PDF_BYTES = 200 << 20

_PDF_FILE = re.compile(r"^(?P<edition>[FA])(?P<year>20\d\d)(?P<number>\d{3})\.pdf$")


def pdf_url(passage: Passage) -> str:
    """Our copy of the passage's issue, opened at its first page."""
    return f"/api/v1/gazette/{passage.pdf_file}#page={passage.page_start}"


def _view(passage: Passage) -> dict[str, Any]:
    out = passage.model_dump(mode="json", exclude={"embed_text"})
    out["pdf_url"] = pdf_url(passage)
    return out


@router.get("/passages/{passage_id}")
async def get_passage(passage_id: str) -> dict[str, Any]:
    if not PASSAGE_ID_RE.match(passage_id):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Not a passage ID, e.g. f2020001.dex-19-379.art5.0",
        )
    deps = configured()
    if deps is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The passage index is not available.",
        )
    passage = (await deps.retriever.get([passage_id])).get(passage_id)
    if passage is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Passage not found.")
    article = await deps.retriever.article(passage)
    twin = (await deps.retriever.twins([passage])).get(passage.twin_id or "")
    return {
        "passage": _view(passage),
        "article": [_view(part) for part in article],
        "twin": _view(twin) if twin is not None else None,
    }


@router.get("/gazette/{pdf_file}", response_class=FileResponse, response_model=None)
async def get_gazette(pdf_file: str, request: Request) -> FileResponse | RedirectResponse:
    found = _PDF_FILE.match(pdf_file)
    if found is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Gazette issue not found."
        )
    settings = request.app.state.workbench_state.settings
    path = settings.gazette_pdf_dir / found["year"] / pdf_file
    # No fragment here, so the browser keeps the #page=N it asked for.
    official = joradp_url(found["edition"], int(found["year"]), int(found["number"]), page=1).split(
        "#"
    )[0]
    if not path.is_file() and not (settings.gazette_fetch and await _fetch(official, path)):
        # No local copy (PDFs never ship with the repo) and none fetched: the official one.
        return RedirectResponse(official, status_code=status.HTTP_307_TEMPORARY_REDIRECT)
    return FileResponse(
        path, media_type="application/pdf", filename=pdf_file, content_disposition_type="inline"
    )


async def _fetch(url: str, path: Path) -> bool:
    """Keep our own copy of one issue, downloaded once from joradp.dz; False if it failed."""
    lock = _FETCH_LOCKS.setdefault(path.name, asyncio.Lock())
    async with lock, _FETCH_SLOTS:
        if path.is_file():  # another request fetched it while this one waited
            return True
        try:
            return await _download(url, path)
        except (httpx.HTTPError, OSError) as exc:
            log.warning("gazette.fetch_failed", issue=path.name, error=type(exc).__name__)
            return False


async def _download(url: str, path: Path) -> bool:
    """Stream ``url`` to ``path`` through a ``.part`` file; only a whole PDF is kept."""
    part = path.with_suffix(".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        async with (
            httpx.AsyncClient(timeout=_FETCH_TIMEOUT_S, follow_redirects=True) as client,
            client.stream("GET", url) as response,
        ):
            if response.status_code != status.HTTP_200_OK:
                log.warning("gazette.fetch_failed", issue=path.name, status=response.status_code)
                return False
            size = 0
            with part.open("wb") as out:
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > _MAX_PDF_BYTES:
                        return False
                    out.write(chunk)
        with part.open("rb") as head:
            if head.read(5) != b"%PDF-":
                log.warning("gazette.fetch_failed", issue=path.name, error="not a PDF")
                return False
        part.replace(path)
        log.info("gazette.fetched", issue=path.name, bytes=size)
        return True
    finally:
        part.unlink(missing_ok=True)

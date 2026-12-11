"""The proof behind a citation (PRD FR-9): a passage by its ID, and the gazette PDF it comes from.

- ``GET /api/v1/passages/{passage_id}``: the passage, its whole article, its twin in the other
  edition, and where to open the gazette page. The permalink the jury can ask for.
- ``GET /api/v1/gazette/{pdf_file}``: our copy of an issue (``F2020001.pdf``), served inline.
  ``pdf_url`` in the passage already carries ``#page=N``. When we hold no copy of the issue, it
  redirects to the official PDF on joradp.dz; the browser keeps ``#page=N`` across the redirect.

Both are public reads of published gazette text: no API key, no LLM call.
"""

import re
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse, RedirectResponse

from workbench.agent.deps import configured
from workbench.legal.models import PASSAGE_ID_RE, Passage, joradp_url

router = APIRouter(prefix="/api/v1", tags=["passages"])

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
    root = request.app.state.workbench_state.settings.gazette_pdf_dir
    path = root / found["year"] / pdf_file
    if not path.is_file():
        # No local copy (PDFs never ship with the repo): send the reader to the official one.
        # No fragment here, so the browser keeps the #page=N it asked for.
        official = joradp_url(
            found["edition"], int(found["year"]), int(found["number"]), page=1
        ).split("#")[0]
        return RedirectResponse(official, status_code=status.HTTP_307_TEMPORARY_REDIRECT)
    return FileResponse(
        path, media_type="application/pdf", filename=pdf_file, content_disposition_type="inline"
    )

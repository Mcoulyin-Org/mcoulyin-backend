"""The scenario tree's next question for the web UI: ``POST /api/v1/interview/next``.

JSON in, JSON out, one step per request (no SSE: a step is one LLM call, two on the first
node). The UI keeps the tree and sends, on every call, the root, the path from the root to the
current node and the passage IDs the previous step returned::

    {"root": {"kind": "question", "text": "…"},
     "path": [{"question_id": "q1", "question": "…", "answer": "CDD", "choice_id": "c1"}],
     "passages": ["f2025090.dex-25-9002.art3.0"]}

``root.kind`` is ``question``, ``brief`` or ``finding``; a ``finding`` root carries the finding
object of a check report (``agent/TRACES.md``). The reply is ``agent/interview.py``'s step:
``{"type": "question", "question": {…}, "passages": […]}`` or
``{"type": "ready", "facts": […], "passages": […], "reason": "…"}``. Limits: ``root.text``
4 000 characters, ``path`` 6 answers of 500 characters, ``passages`` 40 valid IDs. Same auth,
rate limit and error shape as ``/api/v1/tasks``.
"""

from typing import Annotated, Any, Literal

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from workbench.agent.interview import MAX_DEPTH, InterviewRoot, PathStep, next_question
from workbench.api.tasks import _check_rate
from workbench.deps import require_api_key
from workbench.legal.models import PASSAGE_ID_RE

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/api/v1/interview", tags=["interview"])

MAX_ROOT_CHARS = 4_000
MAX_ANSWER_CHARS = 500
MAX_PASSAGES = 40


def _passage_id(value: str) -> str:
    if not PASSAGE_ID_RE.match(value):
        raise ValueError("not a passage ID")
    return value


PassageId = Annotated[str, Field(max_length=120), AfterValidator(_passage_id)]


class FindingIn(BaseModel):
    """A finding as the check report's ``answer`` step gives it; the interview reads ``rule``,
    ``issue`` and ``passages``."""

    model_config = ConfigDict(extra="forbid")

    requirement: int | str | None = None
    status: str | None = Field(default=None, max_length=40)
    rule: str = Field(default="", max_length=2_000)
    issue: str = Field(default="", max_length=2_000)
    fix: str | None = Field(default=None, max_length=2_000)
    clause: dict[str, Any] | str | None = None
    quote: str | None = Field(default=None, max_length=2_000)
    citations: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    passages: list[PassageId] = Field(default_factory=list, max_length=20)


class RootIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["question", "brief", "finding"]
    text: str = Field(min_length=1, max_length=MAX_ROOT_CHARS)
    finding: FindingIn | None = None

    @model_validator(mode="after")
    def _finding_for_finding_roots(self) -> "RootIn":
        if not self.text.strip():
            raise ValueError("empty root text")
        if (self.kind == "finding") != (self.finding is not None):
            raise ValueError("a finding root carries a finding, and only a finding root does")
        return self


class PathStepIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(min_length=1, max_length=20)
    question: str = Field(min_length=1, max_length=MAX_ANSWER_CHARS)
    answer: str = Field(min_length=1, max_length=MAX_ANSWER_CHARS)
    choice_id: str | None = Field(default=None, max_length=20)


class InterviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    root: RootIn
    path: list[PathStepIn] = Field(default_factory=list, max_length=MAX_DEPTH)
    passages: list[PassageId] = Field(default_factory=list, max_length=MAX_PASSAGES)


@router.post("/next")
async def interview_next(
    payload: InterviewRequest,
    request: Request,
    _: Annotated[None, Depends(require_api_key)] = None,
) -> dict[str, Any]:
    _check_rate(request)
    if any(not step.answer.strip() for step in payload.path):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Every answer is needed."
        )
    root = InterviewRoot(
        kind=payload.root.kind,
        text=payload.root.text.strip(),
        finding=payload.root.finding.model_dump() if payload.root.finding else None,
    )
    path = [PathStep(**step.model_dump()) for step in payload.path]
    step = await next_question(root, path, list(payload.passages))
    log.info(
        "api.interview",
        kind=root.kind,
        depth=len(path),
        type=step.type,
        reason=step.reason,
    )
    return step.model_dump(mode="json", exclude_none=True)

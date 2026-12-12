"""Run one task for the web UI through ``agent.solve``, the same entry point as ``./run``.

- ``POST /api/v1/tasks``: JSON ``{"question": …}`` or ``{"brief": …}``, with an optional
  ``instruction`` and ``history`` (the chat so far: ``[{"role", "content"}]``, oldest first).
- ``POST /api/v1/tasks/document``: multipart, ``file`` plus an optional ``instruction`` and
  ``history`` (the same list, as a JSON string). The file is kept in a temporary folder only
  while its task runs.

Only the last 12 history messages are kept, each clipped to 4 000 characters.

A scenario tree leaf adds two optional fields (JSON strings in the multipart form, like
``history``): ``facts``, the user's answers along the path (``[{"question", "answer"}]``, at
most 12, each text at most 500 characters, a non-empty answer), and ``passages``, the passage
IDs its questions relied on (at most 40, each a valid passage ID). The agent gets the facts as
the user's own statements, never cited, and pins the passages first. Both default to empty, so
older clients are unchanged.

Both answer with Server-Sent Events: one ``step`` event per ``TraceStep`` as the agent adds it
(``agent/TRACES.md``), then ``done`` with ``{"record": AnswerRecord, "trace": Trace}``.
``solve`` never raises, so a refusal is a normal ``done`` with ``record.refused``; ``error`` is
sent only if the stream itself breaks. Auth, the rate limit and request validation come first and
answer with an HTTP status. A client that disconnects cancels its task.
"""

import asyncio
import json
import re
import shutil
import tempfile
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from fastapi.sse import format_sse_event
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
)

from workbench.agent import solve
from workbench.deps import require_api_key
from workbench.legal.models import PASSAGE_ID_RE, Task, TraceStep

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/api/v1/tasks", tags=["tasks"])

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
_UNSAFE_NAME = re.compile(r"[^\w.\- ]+")
_CHUNK = 1 << 20


_HISTORY_MESSAGES = 12
_HISTORY_CHARS = 4_000


class HistoryMessage(BaseModel):
    """One prior turn message passed by the UI for follow-up context.

    A long message (a whole draft) is clipped rather than refused: context is a hint, and a
    follow-up must not fail because an earlier answer was long.
    """

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)

    @field_validator("content")
    @classmethod
    def _clip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("empty message")
        return value[:_HISTORY_CHARS]


def _recent(history: list[HistoryMessage]) -> list[HistoryMessage]:
    """Only the latest messages: older turns are dropped, never a reason to refuse the task."""
    return history[-_HISTORY_MESSAGES:]


MAX_FACTS = 12
MAX_FACT_CHARS = 500
MAX_PASSAGES = 40


class Fact(BaseModel):
    """One answer the user gave along a scenario tree path."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(default="", max_length=MAX_FACT_CHARS)
    answer: str = Field(min_length=1, max_length=MAX_FACT_CHARS)

    @field_validator("question", "answer")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()

    @field_validator("answer")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("empty answer")
        return value


def _passage_id(value: str) -> str:
    if not PASSAGE_ID_RE.match(value):
        raise ValueError("not a passage ID")
    return value


PassageId = Annotated[str, Field(max_length=120), AfterValidator(_passage_id)]


class TaskRequest(BaseModel):
    """A question or a brief, as in the task file (a document goes through ``/document``)."""

    model_config = ConfigDict(extra="forbid")

    question: str | None = Field(default=None, max_length=4_000)
    brief: str | None = Field(default=None, max_length=20_000)
    instruction: str | None = Field(default=None, max_length=4_000)
    history: Annotated[list[HistoryMessage], AfterValidator(_recent)] = Field(
        default_factory=list, max_length=100
    )
    facts: list[Fact] = Field(default_factory=list, max_length=MAX_FACTS)
    passages: list[PassageId] = Field(default_factory=list, max_length=MAX_PASSAGES)


_HISTORY_LIST = TypeAdapter(list[HistoryMessage])
_FACT_LIST = TypeAdapter(Annotated[list[Fact], Field(max_length=MAX_FACTS)])
_PASSAGE_LIST = TypeAdapter(Annotated[list[PassageId], Field(max_length=MAX_PASSAGES)])


def _form_list(raw: str | None, adapter: TypeAdapter, message: str) -> tuple:
    """A multipart field holding the JSON list ``/tasks`` takes."""
    if not raw:
        return ()
    try:
        return tuple(adapter.validate_json(raw))
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=message
        ) from exc


def _form_history(raw: str | None) -> tuple[HistoryMessage, ...]:
    """The multipart ``history`` field: the same JSON list ``/tasks`` takes."""
    if not raw:
        return ()
    try:
        return tuple(_recent(_HISTORY_LIST.validate_json(raw)))
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="history must be a JSON list of {role, content} messages.",
        ) from exc


def _check_rate(request: Request) -> None:
    limiter = request.app.state.workbench_state.rate_limiter
    client_ip = request.client.host if request.client else "unknown"
    if limiter is not None and not limiter.allow(client_ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many requests. Please try again shortly.",
        )


def _task(**fields: Any) -> Task:
    try:
        return Task(id=f"ui-{uuid4().hex[:12]}", **fields)
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Send exactly one non-empty question or brief.",
        ) from exc


def _sse(event: str, data: object) -> bytes:
    return format_sse_event(event=event, data_str=json.dumps(data, ensure_ascii=False))


async def _events(
    task: Task,
    base_dir: Path | None,
    upload_dir: Path | None,
    history: Sequence[HistoryMessage] = (),
    facts: Sequence[Fact] = (),
    passages: Sequence[str] = (),
) -> AsyncIterator[bytes]:
    """Steps as the agent adds them, then the result; the agent stops if the client leaves."""
    queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()

    async def on_step(step: TraceStep) -> None:
        await queue.put(("step", step.model_dump(mode="json")))

    async def run() -> None:
        try:
            kwargs: dict[str, Any] = {"base_dir": base_dir, "on_step": on_step}
            if history:
                kwargs["history"] = history
            if facts:
                kwargs["facts"] = facts
            if passages:
                kwargs["passages"] = passages
            record, trace = await solve(task, **kwargs)
            result = {
                "record": record.model_dump(mode="json"),
                "trace": trace.model_dump(mode="json"),
            }
            await queue.put(("done", result))
        except Exception as exc:  # solve never raises; this guards the stream, not the agent
            log.exception("api.task_failed", task_id=task.id)
            await queue.put(
                ("error", {"error": {"code": "task_failed", "message": type(exc).__name__}})
            )
        finally:
            if upload_dir is not None:
                shutil.rmtree(upload_dir, ignore_errors=True)

    worker = asyncio.create_task(run())
    try:
        while True:
            event, data = await queue.get()
            yield _sse(event, data)
            if event != "step":
                return
    finally:
        worker.cancel()


def _stream(
    task: Task,
    base_dir: Path | None = None,
    upload_dir: Path | None = None,
    history: Sequence[HistoryMessage] = (),
    facts: Sequence[Fact] = (),
    passages: Sequence[str] = (),
) -> StreamingResponse:
    log.info("api.task", task_id=task.id, kind=task.kind, facts=len(facts), pinned=len(passages))
    return StreamingResponse(
        _events(task, base_dir, upload_dir, history, facts, passages),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
    )


@router.post("", responses={200: {"content": {"text/event-stream": {}}}})
async def run_task(
    payload: TaskRequest,
    request: Request,
    _: Annotated[None, Depends(require_api_key)] = None,
) -> StreamingResponse:
    _check_rate(request)
    return _stream(
        _task(question=payload.question, brief=payload.brief, instruction=payload.instruction),
        history=tuple(payload.history),
        facts=tuple(payload.facts),
        passages=tuple(payload.passages),
    )


@router.post("/document", responses={200: {"content": {"text/event-stream": {}}}})
async def check_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    instruction: Annotated[str | None, Form(max_length=4_000)] = None,
    history: Annotated[str | None, Form(max_length=200_000)] = None,
    facts: Annotated[str | None, Form(max_length=20_000)] = None,
    passages: Annotated[str | None, Form(max_length=10_000)] = None,
    _: Annotated[None, Depends(require_api_key)] = None,
) -> StreamingResponse:
    _check_rate(request)
    messages = _form_history(history)
    given = _form_list(
        facts,
        _FACT_LIST,
        f"facts must be a JSON list of at most {MAX_FACTS} "
        "{question, answer} objects with a non-empty answer.",
    )
    pinned = _form_list(
        passages,
        _PASSAGE_LIST,
        f"passages must be a JSON list of at most {MAX_PASSAGES} passage IDs.",
    )
    name = _UNSAFE_NAME.sub("_", Path(file.filename or "").name).strip(" .") or "document"
    limit = request.app.state.workbench_state.settings.task_upload_max_mb * _CHUNK
    upload_dir = Path(tempfile.mkdtemp(prefix="task-"))
    try:
        size = 0
        with (upload_dir / name).open("wb") as out:
            while chunk := await file.read(_CHUNK):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"The document is larger than {limit // _CHUNK} MB.",
                    )
                out.write(chunk)
        if size == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="The document is empty."
            )
        task = _task(document=name, instruction=instruction)
    except BaseException:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise
    return _stream(
        task,
        base_dir=upload_dir,
        upload_dir=upload_dir,
        history=messages,
        facts=given,
        passages=pinned,
    )

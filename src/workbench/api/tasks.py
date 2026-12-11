"""Run one task for the web UI through ``agent.solve``, the same entry point as ``./run``.

- ``POST /api/v1/tasks``: JSON ``{"question": …}`` or ``{"brief": …}``, with an optional
  ``instruction``.
- ``POST /api/v1/tasks/document``: multipart, ``file`` plus an optional ``instruction``. The file
  is kept in a temporary folder only while its task runs.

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
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from workbench.agent import solve
from workbench.deps import require_api_key
from workbench.legal.models import Task, TraceStep

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/api/v1/tasks", tags=["tasks"])

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
_UNSAFE_NAME = re.compile(r"[^\w.\- ]+")
_CHUNK = 1 << 20


class HistoryMessage(BaseModel):
    """One prior turn message passed by the UI for follow-up context."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4_000)


class TaskRequest(BaseModel):
    """A question or a brief, as in the task file (a document goes through ``/document``)."""

    model_config = ConfigDict(extra="forbid")

    question: str | None = Field(default=None, max_length=4_000)
    brief: str | None = Field(default=None, max_length=20_000)
    instruction: str | None = Field(default=None, max_length=4_000)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=12)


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
) -> StreamingResponse:
    log.info("api.task", task_id=task.id, kind=task.kind)
    return StreamingResponse(
        _events(task, base_dir, upload_dir, history),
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
    )


@router.post("/document", responses={200: {"content": {"text/event-stream": {}}}})
async def check_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    instruction: Annotated[str | None, Form(max_length=4_000)] = None,
    _: Annotated[None, Depends(require_api_key)] = None,
) -> StreamingResponse:
    _check_rate(request)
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
    return _stream(task, base_dir=upload_dir, upload_dir=upload_dir)

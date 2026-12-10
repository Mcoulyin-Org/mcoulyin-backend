"""Shared data contracts between the four slices (PRD §4). DRAFT until the team freezes it (H1).

Who writes and who reads each model:

- ``Passage``: written by the corpus build (P1), read by retrieval and the agents (P2) and by the
  UI (P4). One passage = one article (or one part of a long article, or the preamble) of one text
  in one issue of one edition. Stored as ``data/passages/{F|A}{YYYY}{NNN}.jsonl`` and as the
  Qdrant payload.
- ``Task``: one entry of the jury's task file, read by the runner (P3) and solved by the agents.
- ``Citation`` / ``AnswerRecord``: one entry of ``answers.json``, in the brief's exact format.
  Written by the agents, validated and written to disk by the runner, shown by the UI.
- ``Trace``: the agent's steps for one task, saved by the runner and streamed to the UI.

Once frozen, changing this file needs a PR approved by all four people (CLAUDE.md).
"""

import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Language = Literal["fr", "ar"]
Edition = Literal["F", "A"]
TaskKind = Literal["question", "document", "brief"]

TextType = Literal[
    "loi",
    "loi_organique",
    "ordonnance",
    "decret_presidentiel",
    "decret_executif",
    "decret_legislatif",
    "arrete",
    "arrete_interministeriel",
    "decision",
    "avis",
    "rectificatif",
    "autre",
]

# Short code used in text_key and passage_id (PRD §4.3).
TYPE_CODES: dict[str, str] = {
    "loi": "loi",
    "loi_organique": "lo",
    "ordonnance": "ord",
    "decret_presidentiel": "dp",
    "decret_executif": "dex",
    "decret_legislatif": "dl",
    "arrete": "arr",
    "arrete_interministeriel": "arri",
    "decision": "dec",
    "avis": "avis",
    "rectificatif": "rect",
    "autre": "autre",
}

EDITION_LANGUAGE: dict[str, str] = {"F": "fr", "A": "ar"}

# {edition}{year}{issue}.{text_key}[~n].{article_key}.{part}, e.g. f2020001.dex-19-379.art5.0
PASSAGE_ID_RE = re.compile(
    r"^(?P<edition>[fa])(?P<year>\d{4})(?P<issue>\d{3})"
    r"\.(?P<text_key>[a-z]+-[0-9a-z-]+)(?:~(?P<dup>\d+))?"
    r"\.(?P<article_key>art\d+[a-z]*|pre|annex\d+|body)"
    r"\.(?P<part>\d+)$"
)
TEXT_KEY_RE = re.compile(r"^[a-z]+-[0-9a-z-]+$")
TEXT_NUMBER_RE = re.compile(r"^\d{2}-\d{1,4}$")  # YY-NNN, ASCII digits


def article_key(article: str | None) -> str:
    """``"5"`` -> ``art5``, ``"5 bis"`` -> ``art5bis``; no article -> ``pre`` (the preamble).

    Annexes (``annex{N}``) and texts without articles (``body``) are named by the chunker
    directly, since ``article`` is null for them too.
    """
    if article is None:
        return "pre"
    return "art" + re.sub(r"\s+", "", article).lower()


def make_passage_id(
    edition: Edition,
    issue_year: int,
    issue_number: int,
    text_key: str,
    art_key: str,
    part: int = 0,
    duplicate: int | None = None,
) -> str:
    """Build a passage ID; ``duplicate`` (2, 3, ...) marks a repeated text_key in one issue."""
    dup = f"~{duplicate}" if duplicate else ""
    passage_id = (
        f"{edition.lower()}{issue_year:04d}{issue_number:03d}.{text_key}{dup}.{art_key}.{part}"
    )
    if not PASSAGE_ID_RE.match(passage_id):
        raise ValueError(f"not a valid passage ID: {passage_id!r}")
    return passage_id


def joradp_url(edition: Edition, issue_year: int, issue_number: int, page: int) -> str:
    """The official PDF of an issue, opened at a page (the one-click proof)."""
    folder = "JO-FRANCAIS" if edition == "F" else "JO-ARABE"
    stem = f"{edition}{issue_year:04d}{issue_number:03d}"
    return f"https://www.joradp.dz/FTP/{folder}/{issue_year:04d}/{stem}.pdf#page={page}"


class Passage(BaseModel):
    """One retrievable, citable piece of the gazette (PRD §4.1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passage_id: str
    text: str = Field(min_length=1)  # cleaned article text incl. its label; LLM context, snippet
    embed_text: str = Field(min_length=1)  # header + text for dense/BM25; never shown
    language: Language  # from the edition, not detected
    edition: Edition

    issue_year: int = Field(ge=2020, le=2026)
    issue_number: int = Field(ge=1, le=999)
    issue_date: date  # Gregorian date from the issue header

    text_type: TextType
    text_number: str | None  # "19-379"; None for unnumbered texts
    text_date: date | None  # signature date
    text_key: str  # "dex-19-379", same in FR and AR
    text_title: str  # full heading, in this edition's language
    citation_text: str = Field(min_length=1)  # exactly what goes into citations[].text

    article: str | None  # "5", "1" (1er / الأولى), "5 bis"; None for preamble, annex, body
    article_label: str  # as printed: "Art. 5", "المادة 5"
    part: int = Field(ge=0)
    part_count: int = Field(ge=1)
    section_path: tuple[str, ...] = ()  # Titre / Chapitre / Section inside the text

    page_start: int = Field(ge=1)  # PDF page index, 1-based
    page_end: int = Field(ge=1)
    pdf_file: str  # "F2020001.pdf", under data/pdf/{year}/
    source_url: str  # joradp_url(...) at page_start
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    amends: tuple[str, ...] = ()  # text_keys this text modifies (best effort)
    twin_id: str | None = None  # same article in the other edition
    extraction: Literal["text", "ocr"]
    token_count: int = Field(ge=0)
    chunker_version: int = Field(ge=1)

    @field_validator("text_key")
    @classmethod
    def _text_key_shape(cls, value: str) -> str:
        if not TEXT_KEY_RE.match(value):
            raise ValueError(f"text_key must look like 'dex-19-379': {value!r}")
        return value

    @field_validator("text_number")
    @classmethod
    def _text_number_shape(cls, value: str | None) -> str | None:
        if value is not None and not TEXT_NUMBER_RE.match(value):
            raise ValueError(f"text_number must be 'YY-NNN' in ASCII digits: {value!r}")
        return value

    @field_validator("twin_id")
    @classmethod
    def _twin_id_shape(cls, value: str | None) -> str | None:
        if value is not None and not PASSAGE_ID_RE.match(value):
            raise ValueError(f"twin_id is not a passage ID: {value!r}")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> "Passage":
        found = PASSAGE_ID_RE.match(self.passage_id)
        if not found:
            raise ValueError(f"passage_id does not match the format: {self.passage_id!r}")
        if self.language != EDITION_LANGUAGE[self.edition]:
            raise ValueError("language must follow the edition (F = fr, A = ar)")
        prefix = f"{self.edition.lower()}{self.issue_year:04d}{self.issue_number:03d}"
        if self.passage_id[:8] != prefix:
            raise ValueError(f"passage_id must start with {prefix!r}")
        if found["text_key"] != self.text_key:
            raise ValueError("passage_id and text_key disagree")
        if int(found["part"]) != self.part:
            raise ValueError("passage_id and part disagree")
        if self.article is not None and found["article_key"] != article_key(self.article):
            raise ValueError("passage_id and article disagree")
        if not self.text_key.startswith(TYPE_CODES[self.text_type] + "-"):
            raise ValueError(f"text_key must start with {TYPE_CODES[self.text_type]!r}-")
        if self.part >= self.part_count:
            raise ValueError("part must be < part_count")
        if self.page_end < self.page_start:
            raise ValueError("page_end must be >= page_start")
        return self


class Task(BaseModel):
    """One task of the jury's file (brief, "Task file"): a question, a document or a brief.

    Unknown extra keys are ignored. A task that is none of the three shapes fails validation;
    the runner turns that into a refused record, never a crash.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    question: str | None = None
    document: str | None = None  # path relative to the task file, e.g. "files/d01.pdf"
    brief: str | None = None
    instruction: str | None = None

    @model_validator(mode="after")
    def _exactly_one_kind(self) -> "Task":
        given = [k for k in ("question", "document", "brief") if getattr(self, k)]
        if len(given) != 1:
            raise ValueError(f"a task needs exactly one of question/document/brief, got {given}")
        return self

    @property
    def kind(self) -> TaskKind:
        if self.question:
            return "question"
        return "document" if self.document else "brief"


class Citation(BaseModel):
    """``{"text": "Décret exécutif n° 19-379", "article": "5"}`` (format: PRD FR-4)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)  # text type + number, in the task's language
    article: str = Field(min_length=1)  # article number only: "5", "1", "12 bis"


class AnswerRecord(BaseModel):
    """One entry of answers.json, exactly the brief's keys and nothing else."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    answer: str
    refused: bool
    citations: list[Citation]
    passages: list[str]  # passage IDs actually used, in order of use, no duplicates

    @model_validator(mode="after")
    def _rules(self) -> "AnswerRecord":
        if self.refused and (self.citations or self.passages):
            raise ValueError("a refused record has empty citations and passages")
        if len(set(self.passages)) != len(self.passages):
            raise ValueError("passages must not repeat")
        bad = [p for p in self.passages if not PASSAGE_ID_RE.match(p)]
        if bad:
            raise ValueError(f"not passage IDs: {bad}")
        return self

    @classmethod
    def refusal(cls, task_id: str, reason: str) -> "AnswerRecord":
        """The always-valid fallback: refused, with a short reason in the task's language."""
        return cls(id=task_id, answer=reason, refused=True, citations=[], passages=[])


StepKind = Literal["plan", "search", "read", "check", "draft", "verify", "answer", "error"]


class TraceStep(BaseModel):
    """One step the agent took: ``title`` is the line the UI shows, ``detail`` holds the rest."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    kind: StepKind
    title: str  # e.g. "Search: durée maximale du CDD (fr, ar)"
    detail: dict[str, Any] = Field(default_factory=dict)  # inputs, outputs, findings (JSON-safe)
    passages: list[str] = Field(default_factory=list)  # passage IDs this step used or produced
    llm_calls: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)


class Trace(BaseModel):
    """Everything the agent did for one task: saved by the runner, streamed to the UI."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    task_kind: TaskKind
    language: Language  # the task's language: the answer is written in it
    model: str  # "provider/model" that served the calls, e.g. "gemini/gemini-3.5-flash-lite"
    steps: list[TraceStep] = Field(default_factory=list)
    outcome: Literal["answered", "refused", "fallback", "error"] = "answered"
    llm_calls: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    duration_ms: int = Field(default=0, ge=0)

    def add(self, kind: StepKind, title: str, **fields: Any) -> TraceStep:
        """Append a step with the next index and return it."""
        step = TraceStep(index=len(self.steps), kind=kind, title=title, **fields)
        self.steps.append(step)
        return step

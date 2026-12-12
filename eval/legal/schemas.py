"""Label schemas and deterministic 80/20 dev/test splitting for legal eval (PRD §6.1)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from workbench.legal.models import Language

Expect = Literal["answer", "refuse"]
Split = Literal["dev", "test"]
DefectCategory = Literal["contradicted", "missing"]

# Standard slice tags (PRD §6.1) so slice reports never fracture on typos.
LEGAL_SLICES = frozenset(
    {
        "article_lookup",
        "numeric",
        "which_text",
        "amendment",
        "cross_lingual",
        "unanswerable",
        "pre_2020",
        "foreign_law",
        "off_topic",
        "noisy",
        "multi_article",
        "arabic_digits",
        "unnumbered",
        "doc_check",
        "draft",
        "contradiction",
        "missing_clause",
        "exception",
    }
)


def split_of(task_id: str, test_share: float = 0.2) -> Split:
    """Deterministic 80/20 dev/test split by base task id (``~`` variants follow their base)."""
    base_id = task_id.split("~", 1)[0]
    bucket = int(hashlib.sha256(base_id.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if bucket < test_share else "dev"


class GoldArticle(BaseModel):
    """Canonical statutory target shared across FR and AR editions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text_key: str = Field(min_length=1)  # e.g. "loi-25-9001", "dex-19-379"
    article: str = Field(min_length=1)  # e.g. "5", "1", "12 bis"
    grade: int = Field(default=3, ge=1, le=3)  # relevance grade for NDCG (3 = primary)


class QALabel(BaseModel):
    """Ground-truth label for one legal question (FR or AR)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    lang: Language
    question: str = Field(min_length=1)
    expect: Expect = "answer"
    gold_articles: tuple[GoldArticle, ...] = ()
    evidence: tuple[str, ...] = ()  # verbatim snippets expected in retrieved passages
    gold: tuple[str, ...] = ()  # key facts/numbers expected in the answer (folded)
    must_not: tuple[str, ...] = ()  # trap strings (e.g. superseded pre-amendment numbers)
    pdf_file: str | None = None
    page: int | None = None
    slices: tuple[str, ...] = ()

    @property
    def split(self) -> Split:
        return split_of(self.id)

    def to_task(self) -> dict[str, str]:
        return {"id": self.id, "question": self.question}


class AltArticle(BaseModel):
    """Another article that states the same rule as a label's gold one (an implementing decree,
    a sibling article): citing it counts as finding the item."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text_key: str = Field(min_length=1)
    article: str = Field(min_length=1)


class DefectLabel(BaseModel):
    """One planted defect in a fictional test document (ContractNLI-style)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    defect_id: str = Field(min_length=1)
    category: DefectCategory
    text_key: str = Field(min_length=1)
    article: str = Field(min_length=1)
    description: str = Field(min_length=1)
    also: tuple[AltArticle, ...] = ()  # accepted alternatives to (text_key, article)


class DocLabel(BaseModel):
    """Ground-truth label for one document-compliance task (FR-6)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    lang: Language
    document: str = Field(min_length=1)  # relative path, e.g. "files/d01.pdf"
    instruction: str = Field(min_length=1)
    defects: tuple[DefectLabel, ...] = ()
    slices: tuple[str, ...] = ()

    @property
    def split(self) -> Split:
        return split_of(self.id)

    def to_task(self) -> dict[str, str]:
        return {"id": self.id, "document": self.document, "instruction": self.instruction}


class ObligationLabel(BaseModel):
    """One legally required obligation expected in a generated draft (FR-7)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    obligation_id: str = Field(min_length=1)
    text_key: str = Field(min_length=1)
    article: str = Field(min_length=1)
    description: str = Field(min_length=1)
    also: tuple[AltArticle, ...] = ()  # accepted alternatives to (text_key, article)


class BriefLabel(BaseModel):
    """Ground-truth label for one legal drafting task (FR-7)."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str = Field(min_length=1)
    lang: Language
    brief: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    expected_obligations: tuple[ObligationLabel, ...] = ()
    required_sections: tuple[str, ...] = ()
    slices: tuple[str, ...] = ()

    @property
    def split(self) -> Split:
        return split_of(self.id)

    def to_task(self) -> dict[str, str]:
        return {"id": self.id, "brief": self.brief, "instruction": self.instruction}


def _load_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    if not path.is_file():
        return []
    rows: list[T] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(model.model_validate_json(line))
    return rows


def load_qa_labels(path: Path) -> list[QALabel]:
    return _load_jsonl(path, QALabel)


def load_doc_labels(path: Path) -> list[DocLabel]:
    return _load_jsonl(path, DocLabel)


def load_brief_labels(path: Path) -> list[BriefLabel]:
    return _load_jsonl(path, BriefLabel)


def write_tasks_file(
    output_path: Path,
    *,
    qa: Sequence[QALabel] = (),
    docs: Sequence[DocLabel] = (),
    briefs: Sequence[BriefLabel] = (),
    only_split: Split | Literal["all"] = "all",
) -> int:
    """Emit a brief-format task list JSON file for ``./run``."""
    tasks: list[dict[str, str]] = []
    for group in (qa, docs, briefs):
        for item in group:
            if only_split == "all" or item.split == only_split:
                tasks.append(item.to_task())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(tasks)

"""The fictional gazette in ``fixtures/legal/passages.jsonl``, loaded as ``Passage`` models."""

from functools import cache
from pathlib import Path

from workbench.legal.models import Passage

PASSAGES_JSONL = Path(__file__).resolve().parent / "fixtures" / "legal" / "passages.jsonl"


@cache
def fixture_passages() -> tuple[Passage, ...]:
    """Every fixture passage, FR edition first, in file order."""
    lines = PASSAGES_JSONL.read_text(encoding="utf-8").splitlines()
    return tuple(Passage.model_validate_json(line) for line in lines if line.strip())


def passage(passage_id: str) -> Passage:
    """One fixture passage by ID; KeyError if it isn't in the fixture."""
    by_id = {p.passage_id: p for p in fixture_passages()}
    return by_id[passage_id]

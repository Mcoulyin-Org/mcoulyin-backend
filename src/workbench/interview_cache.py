"""Reuse a scenario tree step for the same root and path on the same corpus: 0 LLM calls.

Users go back to an earlier question, try another answer, then come back: the same root and
path must not cost calls twice. Only grounded steps are kept (a question with its citations,
or ``ready`` because the facts settle the rule or the path is deep enough), never a failure or
a fallback. The key holds the corpus version (the passage collection and the model), and each
entry expires after a TTL, so a rebuilt index or another model is never served old steps.
Same pattern as ``answer_cache.py``.
"""

import copy
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from threading import Lock
from typing import Any

InterviewKey = tuple[str, str, tuple[tuple[str, str], ...], str, str]


def _norm(text: str) -> str:
    return " ".join(text.casefold().split())


def interview_key(
    kind: str,
    text: str,
    path: Sequence[tuple[str, str]],
    language: str,
    corpus_version: str,
) -> InterviewKey:
    """``text``: the root as the agent reads it (a finding's rule and issue included);
    ``path``: (question_id, answer) pairs, oldest first."""
    return (
        _norm(text),
        kind,
        tuple((qid, _norm(answer)) for qid, answer in path),
        language,
        corpus_version,
    )


class InterviewCache:
    def __init__(
        self, size: int, ttl_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.size = size
        self.ttl_s = ttl_s
        self._clock = clock
        self._items: OrderedDict[InterviewKey, tuple[float, dict[str, Any]]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: InterviewKey) -> dict[str, Any] | None:
        with self._lock:
            hit = self._items.get(key)
            if hit is None:
                return None
            stored, step = hit
            if self._clock() - stored > self.ttl_s:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            return copy.deepcopy(step)

    def put(self, key: InterviewKey, step: dict[str, Any]) -> None:
        if self.size <= 0:
            return
        with self._lock:
            self._items[key] = (self._clock(), copy.deepcopy(step))
            self._items.move_to_end(key)
            while len(self._items) > self.size:
                self._items.popitem(last=False)

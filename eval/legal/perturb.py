"""Deterministic robustness variants for legal Q&A labels (typo, diacritics, noise, filler).

Reuses the pure string transforms in ``eval.e2e.perturb``. Each variant gets ``id = <base>~<kind>``
so ``split_of`` keeps it in the exact same dev/test split as its base question.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from eval.e2e.perturb import KINDS, diacritics, filler, noise, typo
from eval.legal.schemas import QALabel


def legal_variants(
    label: QALabel,
    *,
    seed: int = 0,
    kinds: tuple[str, ...] = KINDS,
) -> Iterator[QALabel]:
    """Yield seeded noisy variants of ``label``; skips kinds that leave the question unchanged."""
    for kind in kinds:
        rng = random.Random(f"{seed}:{label.id}:{kind}")
        if kind == "typo":
            question = typo(label.question, rng)
        elif kind == "diacritics":
            question = diacritics(label.question, rng)
        elif kind == "noise":
            question = noise(label.question, rng)
        else:
            question = filler(label.question, label.lang)
        if question != label.question:
            slices = label.slices if "noisy" in label.slices else (*label.slices, "noisy")
            yield label.model_copy(
                update={"id": f"{label.id}~{kind}", "question": question, "slices": slices}
            )


def flip_rate(rows: Sequence[Mapping[str, Any]]) -> float | None:
    """Share of base cases whose answered/refused outcome changes in any ``~`` variant."""
    base_refused = {r["id"]: bool(r["refused"]) for r in rows if "~" not in r["id"]}
    flips_by_base: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        if "~" in r["id"]:
            base = r["id"].split("~", 1)[0]
            if base in base_refused:
                flips_by_base[base].append(bool(r["refused"]) != base_refused[base])
    if not flips_by_base:
        return None
    flipped = sum(1 for flags in flips_by_base.values() if any(flags))
    return round(flipped / len(flips_by_base), 4)

"""Compare two legal eval result files (``score`` or ``run_retrieval`` JSON).

    uv run python -m eval.legal.compare eval/results/legal/A.json eval/results/legal/B.json

Prints each metric with its signed delta, then every task ID that regressed (pass -> fail) or
was fixed (fail -> pass), ready to paste into a PR description (CLAUDE.md eval discipline).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _metrics_of(run: dict[str, Any]) -> dict[str, Any]:
    if "summary" in run and "metrics" in run["summary"]:
        return dict(run["summary"]["metrics"])
    if "overall" in run:
        return dict(run["overall"])
    return {}


def _passed_of(run: dict[str, Any]) -> dict[str, bool]:
    if "summary" in run:
        s = run["summary"]
        rows = [*(s.get("qa") or ()), *(s.get("docs") or ()), *(s.get("briefs") or ())]
        return {r["id"]: bool(r["passed"]) for r in rows}
    if "rows" in run:
        return {r["id"]: float(r.get("hit@5", 0.0)) >= 1.0 for r in run["rows"]}
    return {}


def compare_runs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    ma, mb = _metrics_of(a), _metrics_of(b)
    metrics: dict[str, dict[str, Any]] = {}
    for name in sorted(set(ma) | set(mb)):
        va, vb = ma.get(name), mb.get(name)
        delta = (
            round(vb - va, 4)
            if isinstance(va, int | float)
            and isinstance(vb, int | float)
            and not isinstance(va, bool)
            and not isinstance(vb, bool)
            else None
        )
        metrics[name] = {"a": va, "b": vb, "delta": delta}

    pa, pb = _passed_of(a), _passed_of(b)
    both = set(pa) & set(pb)
    return {
        "metrics": metrics,
        "regressions": sorted(i for i in both if pa[i] and not pb[i]),
        "fixes": sorted(i for i in both if not pa[i] and pb[i]),
        "only_a": len(set(pa) - set(pb)),
        "only_b": len(set(pb) - set(pa)),
    }


def render_diff(diff: dict[str, Any], name_a: str, name_b: str) -> str:
    lines = [
        f"A = {name_a}",
        f"B = {name_b}",
        "",
        f"{'metric':28} {'A':>10} {'B':>10} {'delta':>10}",
    ]
    for name, row in diff["metrics"].items():
        delta = "" if row["delta"] is None else f"{row['delta']:+.4g}"
        lines.append(f"{name:28} {row['a']!s:>10} {row['b']!s:>10} {delta:>10}")
    lines += [
        "",
        f"regressions ({len(diff['regressions'])}): {', '.join(diff['regressions'])}",
        f"fixes ({len(diff['fixes'])}): {', '.join(diff['fixes'])}",
        f"only in A: {diff['only_a']}, only in B: {diff['only_b']}",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two eval/results/legal/*.json runs.")
    parser.add_argument("a", type=Path, help="Baseline result JSON")
    parser.add_argument("b", type=Path, help="Candidate result JSON")
    args = parser.parse_args(argv)
    run_a = json.loads(args.a.read_text(encoding="utf-8"))
    run_b = json.loads(args.b.read_text(encoding="utf-8"))
    print(render_diff(compare_runs(run_a, run_b), args.a.name, args.b.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Markdown run report generated alongside answers.json (PRD FR-8)."""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from workbench.legal.models import AnswerRecord, Trace


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round(q * (len(ordered) - 1)))
    return float(ordered[idx])


def render_report(
    *,
    app_name: str,
    tasks_path: str,
    output_path: str,
    records: Sequence[AnswerRecord],
    traces: Sequence[Trace],
    wall_s: float,
    resumed_count: int,
    deadline_triggered: bool,
    call_counts: Mapping[str, int] | None = None,
    retried_fallbacks: int = 0,
    recovered_fallbacks: int = 0,
) -> str:
    """Summarize timings, refusals, token usage and providers used."""
    total = len(records)
    refused = sum(1 for r in records if r.refused)
    answered = total - refused
    outcomes = Counter(t.outcome for t in traces)
    kinds = Counter(t.task_kind for t in traces)
    models = Counter(t.model for t in traces)
    durations = [t.duration_ms for t in traces]
    total_calls = sum(t.llm_calls for t in traces)
    total_prompt = sum(t.prompt_tokens for t in traces)
    total_completion = sum(t.completion_tokens for t in traces)

    p50 = round(statistics.median(durations), 1) if durations else 0.0
    p95 = round(_percentile(durations, 0.95), 1)
    now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        f"# {app_name} — Run Report",
        "",
        f"- **Timestamp:** {now}",
        f"- **Tasks file:** `{tasks_path}`",
        f"- **Answers file:** `{output_path}`",
        f"- **Wall time:** {wall_s:.2f} s",
        f"- **Resumed from checkpoint:** {resumed_count}/{total}",
        f"- **Fallback retries:** {recovered_fallbacks}/{retried_fallbacks} recovered",
        f"- **Watchdog triggered:** {'yes' if deadline_triggered else 'no'}",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total tasks | {total} |",
        f"| Answered (`refused: false`) | {answered} |",
        f"| Refused (`refused: true`) | {refused} |",
        f"| Total LLM calls | {total_calls} |",
        f"| Prompt tokens | {total_prompt} |",
        f"| Completion tokens | {total_completion} |",
        f"| Task latency p50 / p95 | {p50} ms / {p95} ms |",
        "",
        "## By task kind",
        "",
        "| Kind | Count |",
        "|---|---|",
        *(f"| {kind} | {count} |" for kind, count in sorted(kinds.items())),
        "",
        "## By outcome",
        "",
        "| Outcome | Count |",
        "|---|---|",
        *(f"| {outcome} | {count} |" for outcome, count in sorted(outcomes.items())),
        "",
        "## Models / providers",
        "",
        "| Provider / Model | Tasks |",
        "|---|---|",
        *(f"| `{model}` | {count} |" for model, count in sorted(models.items())),
        "",
    ]
    nonzero_calls = [
        (model, count) for model, count in sorted((call_counts or {}).items()) if count > 0
    ]
    if nonzero_calls:
        lines.extend(
            [
                "## LLM calls by provider / model",
                "",
                "| Provider / Model | Calls |",
                "|---|---|",
                *(f"| `{model}` | {count} |" for model, count in nonzero_calls),
                "",
            ]
        )
    return "\n".join(lines)

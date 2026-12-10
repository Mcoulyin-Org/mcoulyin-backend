"""CLI entry point: ``python -m workbench.runner tasks.json answers.json``."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from workbench.agent import configure_default
from workbench.runner.engine import RunSummary, run_file
from workbench.runner.settings import RunnerSettings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run",
        description="Run the legal workbench on a task file and write a schema-valid answers.json.",
    )
    parser.add_argument("tasks", type=Path, help="Input tasks JSON file (e.g. samples.json)")
    parser.add_argument("answers", type=Path, help="Output answers JSON file (e.g. answers.json)")
    parser.add_argument("--workers", type=int, default=None, help="Override RUN_WORKERS")
    parser.add_argument(
        "--deadline-min",
        type=float,
        default=None,
        help="Override RUN_DEADLINE_MIN (minutes)",
    )
    parser.add_argument("--report", type=Path, default=None, help="Path for run_report.md")
    parser.add_argument("--no-resume", action="store_true", help="Ignore any existing checkpoint")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    base = RunnerSettings()
    updates = {}
    if args.workers is not None:
        updates["workers"] = args.workers
    if args.deadline_min is not None:
        updates["deadline_min"] = args.deadline_min
    settings = base.model_copy(update=updates) if updates else base

    async def run() -> RunSummary:
        await configure_default()  # retriever + LLM from settings; unset -> every task refused
        return await run_file(
            args.tasks,
            args.answers,
            settings=settings,
            resume=not args.no_resume,
            report_path=args.report,
        )

    summary = asyncio.run(run())
    print(
        f"Wrote {summary.output_path} ({summary.total} tasks: "
        f"{summary.answered} answered, {summary.refused} refused, "
        f"{summary.resumed} resumed) in {summary.wall_s:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

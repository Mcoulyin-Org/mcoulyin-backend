"""CLI entry point: ``python -m workbench.runner tasks.json answers.json``."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from workbench.agent import configure, configure_default
from workbench.runner.bootstrap import CallTracker, MeteredGateway, configured_agents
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
    parser.add_argument(
        "--passages",
        type=Path,
        default=None,
        help="Index passages JSONL file/dir into in-memory Qdrant instead of connecting to Qdrant",
    )
    parser.add_argument("--qdrant-url", default=None, help="Override QDRANT_URL")
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=None,
        help="Local on-disk Qdrant directory (e.g. data/qdrant)",
    )
    parser.add_argument("--collection", default=None, help="Override PASSAGES_COLLECTION")
    parser.add_argument("--record", type=Path, default=None, help="Record LLM replies to DIR")
    parser.add_argument("--replay", type=Path, default=None, help="Replay LLM replies from DIR")
    parser.add_argument(
        "--max-llm-calls", type=int, default=None, help="Cap live LLM calls for this run"
    )
    parser.add_argument("--no-verify", action="store_true", help="Disable claim verifier (A/B)")
    parser.add_argument(
        "--no-bootstrap",
        action="store_true",
        help="Skip configuring retriever/gateway (refuses all tasks safely)",
    )
    parser.add_argument("--report", type=Path, default=None, help="Path for run_report.md")
    parser.add_argument("--no-resume", action="store_true", help="Ignore any existing checkpoint")
    parser.add_argument(
        "--retry-fallback",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Retry tasks with outcome=fallback once after the main pass (default: enabled)",
    )
    return parser


async def _run_cli(args: argparse.Namespace, settings: RunnerSettings) -> RunSummary:
    if args.no_bootstrap:
        return await run_file(
            args.tasks,
            args.answers,
            settings=settings,
            resume=not args.no_resume,
            report_path=args.report,
        )
    default_collection = RunnerSettings.model_fields["passages_collection"].default
    qdrant_path = args.qdrant_path if args.qdrant_path is not None else settings.qdrant_path
    custom_bootstrap = any(
        (
            args.passages,
            args.qdrant_url,
            qdrant_path is not None,
            args.collection,
            args.record,
            args.replay,
            args.max_llm_calls is not None,
            args.no_verify,
            settings.passages_collection != default_collection,
        )
    )
    if custom_bootstrap:
        tracker = CallTracker(max_calls=args.max_llm_calls)
        async with configured_agents(
            runner_settings=settings,
            passages_path=args.passages,
            qdrant_url=args.qdrant_url,
            qdrant_path=qdrant_path,
            collection=args.collection or settings.passages_collection,
            record_dir=args.record,
            replay_dir=args.replay,
            max_llm_calls=args.max_llm_calls,
            tracker=tracker,
        ):
            return await run_file(
                args.tasks,
                args.answers,
                settings=settings,
                resume=not args.no_resume,
                report_path=args.report,
                call_counts=tracker.calls_by_model,
            )

    deps = await configure_default()
    tracker = CallTracker()
    if deps is not None:
        if not settings.verify:
            deps.verify = False
        deps.generator = MeteredGateway(deps.generator, tracker)
        if deps.rewrite_generator is not None:
            deps.rewrite_generator = MeteredGateway(deps.rewrite_generator, tracker)
    try:
        return await run_file(
            args.tasks,
            args.answers,
            settings=settings,
            resume=not args.no_resume,
            report_path=args.report,
            call_counts=tracker.calls_by_model,
        )
    finally:
        configure(None)
        if deps is not None:
            await deps.retriever.client.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.record and args.replay:
        print("ERROR: --record and --replay cannot be used together", file=sys.stderr)
        return 2
    if args.max_llm_calls is not None and args.max_llm_calls < 0:
        print("ERROR: --max-llm-calls must be >= 0", file=sys.stderr)
        return 2
    if args.qdrant_url and args.qdrant_path is not None:
        print("ERROR: --qdrant-url and --qdrant-path cannot be used together", file=sys.stderr)
        return 2

    base = RunnerSettings()
    updates: dict[str, object] = {}
    if args.workers is not None:
        updates["workers"] = args.workers
    if args.deadline_min is not None:
        updates["deadline_min"] = args.deadline_min
    if args.collection is not None:
        updates["passages_collection"] = args.collection
    if args.no_verify:
        updates["verify"] = False
    if args.retry_fallback is not None:
        updates["retry_fallbacks"] = args.retry_fallback
    settings = base.model_copy(update=updates) if updates else base

    try:
        summary = asyncio.run(_run_cli(args, settings))
    except FileNotFoundError:
        print(f"ERROR: tasks file not found: {args.tasks}", file=sys.stderr)
        return 2
    retried = getattr(summary, "retried_fallbacks", 0)
    recovered = getattr(summary, "recovered_fallbacks", 0)
    retry_note = f", {recovered}/{retried} fallbacks recovered" if retried else ""
    print(
        f"Wrote {summary.output_path} ({summary.total} tasks: "
        f"{summary.answered} answered, {summary.refused} refused, "
        f"{summary.resumed} resumed{retry_note}) in {summary.wall_s:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

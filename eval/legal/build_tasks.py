"""Build brief-format ``tasks_dev.json`` and ``tasks_test.json`` from ``eval/legal/labels_*.jsonl``.

Usage:
    uv run python -m eval.legal.build_tasks --labels eval/legal --out eval/legal
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from eval.legal.schemas import (
    load_brief_labels,
    load_doc_labels,
    load_qa_labels,
    write_tasks_file,
)


def build_split_files(labels_dir: Path, out_dir: Path) -> tuple[int, int]:
    qa = load_qa_labels(labels_dir / "labels_qa.jsonl")
    docs = load_doc_labels(labels_dir / "labels_docs.jsonl")
    briefs = load_brief_labels(labels_dir / "labels_briefs.jsonl")
    n_dev = write_tasks_file(
        out_dir / "tasks_dev.json", qa=qa, docs=docs, briefs=briefs, only_split="dev"
    )
    n_test = write_tasks_file(
        out_dir / "tasks_test.json", qa=qa, docs=docs, briefs=briefs, only_split="test"
    )
    return n_dev, n_test


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate tasks_dev.json and tasks_test.json.")
    parser.add_argument("--labels", type=Path, default=Path("eval/legal"))
    parser.add_argument("--out", type=Path, default=Path("eval/legal"))
    args = parser.parse_args(argv)
    n_dev, n_test = build_split_files(args.labels, args.out)
    print(f"Wrote {n_dev} dev tasks and {n_test} test tasks into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

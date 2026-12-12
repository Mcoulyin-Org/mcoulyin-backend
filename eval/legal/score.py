"""End-to-end legal eval scorer (PRD §6.2–6.3).

Scores an ``answers.json`` produced by ``./run`` against ``labels_{qa,docs,briefs}.jsonl`` and
writes ``eval/results/legal/<UTC>-<label>.{json,md}``.

Usage:
    uv run python -m eval.legal.score out/dev.json --labels eval/legal --label dev
    uv run python -m eval.legal.score out/dev.json --trace out/dev.trace.jsonl --judge
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from eval.legal import metrics as m
from eval.legal.judge import LegalJudge
from eval.legal.perturb import flip_rate
from eval.legal.schemas import (
    BriefLabel,
    DefectLabel,
    DocLabel,
    ObligationLabel,
    QALabel,
    load_brief_labels,
    load_doc_labels,
    load_qa_labels,
)
from eval.metrics import fold
from workbench.legal.models import AnswerRecord, Passage, Trace

REPO = Path(__file__).resolve().parents[2]
THRESHOLDS = Path(__file__).with_name("thresholds.json")
RESULTS_DIR = REPO / "eval" / "results" / "legal"


def _load_passages(path: Path | None) -> dict[str, Passage]:
    if path is None or not path.exists():
        return {}
    files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
    out: dict[str, Passage] = {}
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = Passage.model_validate_json(line)
                out[p.passage_id] = p
    return out


def _load_traces(path: Path | None) -> dict[str, Trace]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, Trace] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            tr = Trace.model_validate_json(line)
            out[tr.task_id] = tr
    return out


def _retrieved_keys(trace: Trace | None) -> set[tuple[str, str]]:
    if trace is None:
        return set()
    keys: set[tuple[str, str]] = set()
    for step in trace.steps:
        for pid in step.passages:
            parsed = m.passage_text_key_and_article(pid)
            if parsed is not None:
                keys.add(parsed)
    return keys


def _qa_failure_cause(row: Mapping[str, Any]) -> str | None:
    if row["passed"]:
        return None
    if not row["schema_ok"]:
        return "schema_error"
    if row["expect"] == "refuse":
        return "answered_unanswerable" if not row["refused"] else "other"
    if row.get("retrieved") is False:
        return "retrieval_miss"
    if row["refused"]:
        return "false_refusal"
    if not row["integrity_ok"]:
        return "citation_integrity"
    if row["must_not_hits"]:
        return "must_not_trap"
    if not row["gold_ok"]:
        return "wrong_answer"
    if not row["citation_em"]:
        return "citation_miss"
    if not row["language_ok"]:
        return "wrong_language"
    if row.get("judge_unfaithful"):
        return "unfaithful"
    return "other"


def _score_qa_item(
    label: QALabel,
    record: AnswerRecord | None,
    trace: Trace | None,
    passages: Mapping[str, Passage],
    judge: LegalJudge | None,
) -> dict[str, Any]:
    gold_keys = {m.match_key(g.text_key, g.article) for g in label.gold_articles}
    if record is None:
        return {
            "id": label.id,
            "kind": "question",
            "lang": label.lang,
            "expect": label.expect,
            "slices": list(label.slices),
            "schema_ok": False,
            "passed": False,
            "refused": True,
            "cause": "schema_error",
        }

    known = set(passages) if passages else None
    integrity_ok, integrity_err = m.passage_integrity(record, known)
    lang_ok = m.answer_language_match(record.answer, label.lang)
    cit_lang_ok = m.citation_language_match(record.citations, label.lang)
    purity = m.script_purity(record.answer, label.lang)
    traps = m.must_not_hits(record.answer, label.must_not)

    retrieved: bool | None = None
    if label.expect == "answer" and gold_keys and trace is not None:
        retrieved = bool(_retrieved_keys(trace) & gold_keys)

    if label.expect == "refuse":
        passed = record.refused and integrity_ok and lang_ok and not traps
        row: dict[str, Any] = {
            "id": label.id,
            "kind": "question",
            "lang": label.lang,
            "expect": "refuse",
            "slices": list(label.slices),
            "schema_ok": True,
            "refused": record.refused,
            "integrity_ok": integrity_ok,
            "integrity_err": integrity_err,
            "language_ok": lang_ok,
            "citation_lang_ok": cit_lang_ok,
            "script_purity": purity,
            "must_not_hits": traps,
            "passed": passed,
        }
        row["cause"] = _qa_failure_cause(row)
        return row

    gold_ok, missing_gold = m.gold_match(record.answer, label.gold)
    cit_m = m.citation_key_metrics(record.passages, gold_keys)
    cit_em = bool(cit_m["exact_match"]) if gold_keys else bool(record.citations)
    evidence_ok: bool | None = None
    if label.evidence and passages:
        cited_blob = fold(" ".join(passages[p].text for p in record.passages if p in passages))
        evidence_ok = any(fold(ev) in cited_blob for ev in label.evidence)

    judge_out: dict[str, Any] | None = None
    judge_unfaithful = False
    if judge is not None and not record.refused and record.passages:
        cited_texts = {pid: passages[pid].text for pid in record.passages if pid in passages} or {
            pid: pid for pid in record.passages
        }
        judge_out = judge.judge_qa(record.answer, cited_texts, label.gold)
        if judge_out and judge_out["citation_recall"] < 1.0:
            judge_unfaithful = True

    passed = (
        not record.refused
        and integrity_ok
        and gold_ok
        and cit_em
        and lang_ok
        and not traps
        and not judge_unfaithful
    )
    row = {
        "id": label.id,
        "kind": "question",
        "lang": label.lang,
        "expect": "answer",
        "slices": list(label.slices),
        "schema_ok": True,
        "refused": record.refused,
        "retrieved": retrieved,
        "integrity_ok": integrity_ok,
        "integrity_err": integrity_err,
        "gold_ok": gold_ok,
        "missing_gold": missing_gold,
        "citation_em": cit_em,
        "citation_f1_key": cit_m["f1"],
        "evidence_ok": evidence_ok,
        "language_ok": lang_ok,
        "citation_lang_ok": cit_lang_ok,
        "script_purity": purity,
        "must_not_hits": traps,
        "judge": judge_out,
        "judge_unfaithful": judge_unfaithful,
        "passed": passed,
    }
    row["cause"] = _qa_failure_cause(row)
    return row


def _accepted_keys(item: DefectLabel | ObligationLabel) -> set[tuple[str, str]]:
    """The item's gold ``(text_key, article)`` key and its ``also`` alternatives."""
    return {m.match_key(item.text_key, item.article)} | {
        m.match_key(a.text_key, a.article) for a in item.also
    }


def _score_doc_item(
    label: DocLabel,
    record: AnswerRecord | None,
    passages: Mapping[str, Passage],
    judge: LegalJudge | None,
) -> dict[str, Any]:
    if record is None:
        return {
            "id": label.id,
            "kind": "document",
            "lang": label.lang,
            "schema_ok": False,
            "passed": False,
        }
    known = set(passages) if passages else None
    integrity_ok, _ = m.passage_integrity(record, known)
    lang_ok = m.answer_language_match(record.answer, label.lang)
    item_keys = [_accepted_keys(d) for d in label.defects]
    judge_out = (
        judge.judge_doc_defects(record.answer, label.defects)
        if (judge is not None and not record.refused and label.defects)
        else None
    )
    return {
        "id": label.id,
        "kind": "document",
        "lang": label.lang,
        "schema_ok": True,
        "refused": record.refused,
        "integrity_ok": integrity_ok,
        "language_ok": lang_ok,
        "citation_recall_key": m.item_key_recall(record.passages, item_keys),
        "judge": judge_out,
        "passed": not record.refused and integrity_ok and lang_ok,
    }


def _score_brief_item(
    label: BriefLabel,
    record: AnswerRecord | None,
    passages: Mapping[str, Passage],
    judge: LegalJudge | None,
) -> dict[str, Any]:
    if record is None:
        return {
            "id": label.id,
            "kind": "brief",
            "lang": label.lang,
            "schema_ok": False,
            "passed": False,
        }
    known = set(passages) if passages else None
    integrity_ok, _ = m.passage_integrity(record, known)
    lang_ok = m.answer_language_match(record.answer, label.lang)
    hygiene = m.placeholder_hygiene(record.answer)
    sec_cov = m.section_coverage(record.answer, label.required_sections)
    item_keys = [_accepted_keys(o) for o in label.expected_obligations]
    judge_out = None
    if judge is not None and not record.refused and label.expected_obligations:
        cited_texts = {pid: passages[pid].text for pid in record.passages if pid in passages}
        judge_out = judge.judge_draft(record.answer, cited_texts, label.expected_obligations)
    return {
        "id": label.id,
        "kind": "brief",
        "lang": label.lang,
        "schema_ok": True,
        "refused": record.refused,
        "integrity_ok": integrity_ok,
        "language_ok": lang_ok,
        "hygiene_clean": hygiene["clean"],
        "section_coverage": sec_cov,
        "citation_recall_key": m.item_key_recall(record.passages, item_keys),
        "judge": judge_out,
        "passed": bool(not record.refused and integrity_ok and lang_ok and hygiene["clean"]),
    }


def evaluate_answers(
    answers_path: Path,
    *,
    qa_labels: Sequence[QALabel] = (),
    doc_labels: Sequence[DocLabel] = (),
    brief_labels: Sequence[BriefLabel] = (),
    trace_path: Path | None = None,
    passages_path: Path | None = None,
    judge: LegalJudge | None = None,
    only_split: str = "all",
    watch_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Grade ``answers_path`` across Q&A, documents, briefs, bilingual parity and traces."""
    raw = json.loads(answers_path.read_text(encoding="utf-8"))
    by_id: dict[str, AnswerRecord] = {}
    schema_errors = 0
    for item in raw if isinstance(raw, list) else []:
        try:
            rec = AnswerRecord.model_validate(item)
            by_id[rec.id] = rec
        except ValidationError:
            schema_errors += 1

    passages = _load_passages(passages_path)
    traces = _load_traces(trace_path)

    qa = [x for x in qa_labels if only_split == "all" or x.split == only_split]
    docs = [x for x in doc_labels if only_split == "all" or x.split == only_split]
    briefs = [x for x in brief_labels if only_split == "all" or x.split == only_split]

    qa_rows = [_score_qa_item(q, by_id.get(q.id), traces.get(q.id), passages, judge) for q in qa]
    doc_rows = [_score_doc_item(d, by_id.get(d.id), passages, judge) for d in docs]
    brief_rows = [_score_brief_item(b, by_id.get(b.id), passages, judge) for b in briefs]
    all_rows = qa_rows + doc_rows + brief_rows

    ans_rows = [r for r in qa_rows if r["expect"] == "answer" and r["schema_ok"]]
    ref_rows = [r for r in qa_rows if r["expect"] == "refuse" and r["schema_ok"]]
    ref_m = m.refusal_metrics([r["refused"] for r in ans_rows], [r["refused"] for r in ref_rows])

    def _lang_gold(lang: str) -> float | None:
        sub = [r for r in ans_rows if r["lang"] == lang]
        return m.mean([float(r["gold_ok"]) for r in sub])

    fr_gold, ar_gold = _lang_gold("fr"), _lang_gold("ar")
    by_lang: dict[str, dict[str, Any]] = {}
    for lang in ("fr", "ar"):
        sub_a = [r for r in ans_rows if r["lang"] == lang]
        sub_u = [r for r in ref_rows if r["lang"] == lang]
        by_lang[lang] = {
            "answerable": len(sub_a),
            "gold_rate": m.mean([float(r["gold_ok"]) for r in sub_a]),
            "citation_em_rate": m.mean([float(r["citation_em"]) for r in sub_a]),
            "language_match_rate": m.mean([float(r["language_ok"]) for r in sub_a + sub_u]),
            "unanswerable": len(sub_u),
            "refusal_recall": m.mean([float(r["refused"]) for r in sub_u]),
        }

    causes = Counter(r["cause"] for r in qa_rows if r.get("cause"))
    cause_breakdown: dict[str, dict[str, Any]] = {}
    for cause_name in sorted(causes, key=lambda c: -causes[c]):
        matching = [r for r in qa_rows if r.get("cause") == cause_name]
        cause_breakdown[cause_name] = {
            "total": len(matching),
            "fr": sum(1 for r in matching if r["lang"] == "fr"),
            "ar": sum(1 for r in matching if r["lang"] == "ar"),
            "ids": [r["id"] for r in matching],
        }

    overall_fail = sum(1 for r in qa_rows if not r["passed"]) / len(qa_rows) if qa_rows else 0.0
    by_slice: dict[str, dict[str, Any]] = {}
    slice_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in qa_rows:
        for sl in r.get("slices", ()):
            slice_buckets[sl].append(r)
    for sl, items in sorted(slice_buckets.items()):
        passed_n = sum(1 for i in items if i["passed"])
        failed_n = len(items) - passed_n
        fail_rate = failed_n / len(items) if items else 0.0
        lift = round(fail_rate / overall_fail, 2) if overall_fail > 0 else 0.0
        by_slice[sl] = {
            "n": len(items),
            "passed": passed_n,
            "failed": failed_n,
            "rate": m.mean([float(i["passed"]) for i in items]),
            "fail_rate": round(fail_rate, 4),
            "lift": lift,
        }

    valid_rows = [r for r in all_rows if r["schema_ok"]]
    ev_ran = [float(r["evidence_ok"]) for r in ans_rows if r.get("evidence_ok") is not None]
    metrics: dict[str, Any] = {
        "tasks_evaluated": len(all_rows),
        "schema_errors": schema_errors,
        "schema_valid_rate": m.mean([float(r["schema_ok"]) for r in all_rows]),
        "passage_integrity_rate": m.mean([float(r["integrity_ok"]) for r in valid_rows]),
        "language_match_rate": m.mean([float(r["language_ok"]) for r in valid_rows]),
        "qa_gold_rate": m.mean([float(r["gold_ok"]) for r in ans_rows]),
        "qa_gold_rate_fr": fr_gold,
        "qa_gold_rate_ar": ar_gold,
        "qa_gold_parity_gap": m.parity_gap(fr_gold, ar_gold),
        "citation_em_rate": m.mean([float(r["citation_em"]) for r in ans_rows]),
        "citation_f1_key": m.mean([float(r["citation_f1_key"]) for r in ans_rows]),
        "evidence_rate": m.mean(ev_ran),
        "flip_rate": flip_rate(qa_rows),
        "must_not_hits": sum(len(r.get("must_not_hits", ())) for r in qa_rows),
        **ref_m,
    }

    alce_judged = [r["judge"] for r in ans_rows if r.get("judge")]
    if alce_judged:
        metrics["alce_citation_recall"] = m.mean([j["citation_recall"] for j in alce_judged])
        metrics["alce_citation_precision"] = m.mean([j["citation_precision"] for j in alce_judged])
        metrics["alce_citation_f1"] = m.mean([j["citation_f1"] for j in alce_judged])

    doc_judged = [r["judge"] for r in doc_rows if r.get("judge")]
    if doc_judged:
        metrics["doc_defect_recall"] = m.mean([j["recall"] for j in doc_judged])
        metrics["doc_defect_precision"] = m.mean([j["precision"] for j in doc_judged])
        metrics["doc_defect_f2"] = m.mean([j["f2"] for j in doc_judged])
        metrics["doc_article_accuracy"] = m.mean([j["article_accuracy"] for j in doc_judged])

    draft_judged = [r["judge"] for r in brief_rows if r.get("judge")]
    if draft_judged:
        metrics["draft_factscore"] = m.mean([j["factscore"]["penalized"] for j in draft_judged])
        metrics["draft_obligation_coverage"] = m.mean(
            [j["obligation_coverage"] for j in draft_judged]
        )

    trace_list = [traces[r["id"]] for r in all_rows if r["id"] in traces]
    ops = {}
    if trace_list:
        durs = sorted(t.duration_ms for t in trace_list)
        ops = {
            "tasks_with_trace": len(trace_list),
            "p50_ms": round(statistics.median(durs), 1),
            "p95_ms": durs[min(len(durs) - 1, round(0.95 * (len(durs) - 1)))],
            "avg_llm_calls": round(sum(t.llm_calls for t in trace_list) / len(trace_list), 2),
            "models": dict(Counter(t.model for t in trace_list)),
        }

    row_by_id = {r["id"]: r for r in all_rows}
    watched = {
        wid: (
            "pass"
            if row_by_id[wid]["passed"]
            else f"fail ({row_by_id[wid].get('cause') or 'failed'})"
        )
        if wid in row_by_id
        else "not_found"
        for wid in watch_ids
    }
    failures = [
        {
            "id": r["id"],
            "kind": r["kind"],
            "lang": r["lang"],
            "cause": r.get("cause") or "failed",
            "detail": r.get("integrity_err")
            or (f"missing gold: {r['missing_gold']}" if r.get("missing_gold") else ""),
        }
        for r in all_rows
        if not r["passed"]
    ]

    return {
        "metrics": metrics,
        "by_lang": by_lang,
        "by_slice": by_slice,
        "causes": dict(causes),
        "cause_breakdown": cause_breakdown,
        "watched": watched,
        "failures": failures,
        "ops": ops,
        "qa": qa_rows,
        "docs": doc_rows,
        "briefs": brief_rows,
    }


def evaluate_scorecard(
    metrics: Mapping[str, Any], thresholds: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for t in thresholds:
        val = metrics.get(t["metric"])
        if val is None:
            ok = None
        elif t["op"] == "<=":
            ok = val <= t["value"]
        else:
            ok = val >= t["value"]
        rows.append(
            {"metric": t["metric"], "value": val, "op": t["op"], "limit": t["value"], "ok": ok}
        )
    return rows


def render_markdown(
    summary: Mapping[str, Any], scorecard: Sequence[Mapping[str, Any]], label: str
) -> str:
    lines = [
        f"# Legal Eval — {label}",
        "",
        "| Metric | Value | Threshold | OK |",
        "|---|---|---|---|",
    ]
    for row in scorecard:
        mark = {True: "yes", False: "**NO**", None: "n/a"}[row["ok"]]
        lines.append(f"| {row['metric']} | {row['value']} | {row['op']} {row['limit']} | {mark} |")
    lines += [
        "",
        "## Bilingual Parity (FR vs AR)",
        "",
        "| Lang | Answerable | Gold | Citation EM | Lang Match | Unanswerable | Refusal Recall |",
        "|---|---|---|---|---|---|---|",
    ]
    for lang, g in summary["by_lang"].items():
        lines.append(
            f"| {lang} | {g['answerable']} | {g['gold_rate']} | {g['citation_em_rate']} "
            f"| {g['language_match_rate']} | {g['unanswerable']} | {g['refusal_recall']} |"
        )
    if summary.get("cause_breakdown"):
        lines += [
            "",
            "## Why Q&A Cases Failed",
            "",
            "| Cause | Total | FR | AR | Cases |",
            "|---|---|---|---|---|",
        ]
        for cause, info in summary["cause_breakdown"].items():
            shown = ", ".join(info["ids"][:10]) + (" ..." if len(info["ids"]) > 10 else "")
            lines.append(f"| {cause} | {info['total']} | {info['fr']} | {info['ar']} | {shown} |")
    if summary["by_slice"]:
        lines += [
            "",
            "## By Slice (failure lift)",
            "",
            "| Slice | Passed | Failed | Rate | Lift |",
            "|---|---|---|---|---|",
        ]
        for sl, g in sorted(summary["by_slice"].items(), key=lambda kv: -kv[1].get("lift", 0)):
            lines.append(
                f"| {sl} | {g['passed']}/{g['n']} | {g.get('failed', 0)} "
                f"| {g['rate']} | {g.get('lift', 0)} |"
            )
    if summary.get("watched"):
        lines += ["", "## Watched Cases", "", "| Case | Status |", "|---|---|"]
        for wid, st in summary["watched"].items():
            lines.append(f"| {wid} | {st} |")
    if summary["ops"]:
        ops = summary["ops"]
        lines += [
            "",
            "## Operational Telemetry",
            "",
            f"- Latency p50 / p95: {ops['p50_ms']} ms / {ops['p95_ms']} ms",
            f"- Avg LLM calls/task: {ops['avg_llm_calls']}",
            f"- Models: `{ops['models']}`",
        ]
    if summary.get("failures"):
        lines += [
            "",
            "<details><summary>All failed cases</summary>",
            "",
            "| Case | Kind | Lang | Cause | Detail |",
            "|---|---|---|---|---|",
        ]
        for f in summary["failures"]:
            detail = str(f.get("detail") or "").replace("|", "/")
            lines.append(f"| {f['id']} | {f['kind']} | {f['lang']} | {f['cause']} | {detail} |")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score answers.json against eval/legal labels.")
    parser.add_argument("answers", type=Path, help="Path to answers.json produced by ./run")
    parser.add_argument("--labels", type=Path, default=Path("eval/legal"))
    parser.add_argument("--trace", type=Path, default=None, help="Optional answers.trace.jsonl")
    parser.add_argument("--passages", type=Path, default=None, help="Optional passages JSONL/dir")
    parser.add_argument("--label", default="dev", help="Run label for result filename")
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--judge", action="store_true", help="Enable cached EVAL_JUDGE_* scoring")
    parser.add_argument("--max-judge-calls", type=int, default=60)
    parser.add_argument("--watch", nargs="*", default=(), help="Track specific case IDs in report")
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args(argv)

    judge = LegalJudge.from_env(max_calls=args.max_judge_calls) if args.judge else None
    summary = evaluate_answers(
        args.answers,
        qa_labels=load_qa_labels(args.labels / "labels_qa.jsonl"),
        doc_labels=load_doc_labels(args.labels / "labels_docs.jsonl"),
        brief_labels=load_brief_labels(args.labels / "labels_briefs.jsonl"),
        trace_path=args.trace,
        passages_path=args.passages,
        judge=judge,
        only_split=args.split,
        watch_ids=args.watch,
    )
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    scorecard = evaluate_scorecard(summary["metrics"], thresholds)
    md = render_markdown(summary, scorecard, args.label)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    stem = args.out_dir / f"{stamp}-{args.label}"
    stem.with_suffix(".json").write_text(
        json.dumps({"summary": summary, "scorecard": scorecard}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    return 1 if any(row["ok"] is False for row in scorecard) else 0


if __name__ == "__main__":
    sys.exit(main())

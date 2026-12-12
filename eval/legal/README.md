# Legal Evaluation Suite (`eval/legal/`)

Structured evaluation for the Algerian Legal Workbench (PRD §6). All labels are versioned JSONL
files; the 80/20 dev/test split is computed deterministically by SHA-256 hash of each task `id`.
**Never tune on `tasks_test.json`** — P3 runs the test split only at the planned milestones.

## 1. Label Formats

### Q&A (`eval/legal/labels_qa.jsonl`) — 120 questions (60 FR / 60 AR, ~30 per teammate)
One JSON object per line:
```json
{"id":"qa_fr_001","lang":"fr","question":"Quelle est la durée maximale du CDD ?","expect":"answer","gold_articles":[{"text_key":"dex-25-9002","article":"3"}],"evidence":["trente-six (36) mois"],"gold":["36 mois"],"must_not":["24 mois"],"pdf_file":"F2025090.pdf","page":9,"slices":["numeric","amendment"]}
{"id":"qa_fr_099","lang":"fr","question":"Quel est le taux d'imposition en France ?","expect":"refuse","slices":["unanswerable"]}
```

### Document Checks (`eval/legal/labels_docs.jsonl`) — 8 fictional docs (4 FR / 4 AR, P4)
Put fictional PDF/DOCX files under `eval/legal/files/`:
```json
{"id":"doc_fr_01","lang":"fr","document":"files/d01_contrat.pdf","instruction":"Vérifie ce contrat de travail.","defects":[{"defect_id":"d1","category":"contradicted","text_key":"loi-25-9001","article":"12 bis","description":"Période d'essai de 12 mois > 6 mois"}]}
```

### Drafting Briefs (`eval/legal/labels_briefs.jsonl`) — 8 briefs (4 FR / 4 AR)
```json
{"id":"brief_ar_01","lang":"ar","brief":"عقد عمل محدد المدة لإطار لمدة 6 أشهر","instruction":"حرر العقد مع الاستشهاد بالمواد.","expected_obligations":[{"obligation_id":"ob1","text_key":"loi-25-9001","article":"12 bis","description":"تحديد فترة التجربة بما لا يتجاوز 6 أشهر"}],"required_sections":["الأطراف","الموضوع","فترة التجربة"]}
```

A defect or an obligation may list `"also": [{"text_key": "…", "article": "…"}]`: other articles
that state the same rule (an implementing decree, the amended article). Citing the gold article
or any of them counts as finding the item (`citation_recall_key`).

## 2. Commands

```bash
# Generate tasks_dev.json and tasks_test.json
uv run python -m eval.legal.build_tasks --labels eval/legal --out eval/legal

# Zero-LLM retrieval eval (lexical baseline or Qdrant PassageRetriever)
uv run python -m eval.legal.run_retrieval --backend qdrant --qdrant-url http://localhost:6333 --collection jo_passages --label v1 --split dev

# Full end-to-end dev run (use --record / --replay to protect shared LLM quota)
./run eval/legal/tasks_dev.json out/dev.json --record eval/legal/recordings
uv run python -m eval.legal.score out/dev.json --trace out/dev.trace.jsonl --passages data/passages --label v1 --split dev

# Re-run and re-score with zero LLM quota spent
./run eval/legal/tasks_dev.json out/dev.json --replay eval/legal/recordings --no-resume

# Compare two runs (metric deltas + regressions + fixes for PR descriptions)
uv run python -m eval.legal.compare eval/results/legal/A.json eval/results/legal/B.json

# Watch specific hard cases in the scorecard report
uv run python -m eval.legal.score out/dev.json --watch qa_ar_003 qa_fr_012 --label fix-ar
```

Reports are written to `eval/results/legal/<UTC>-<label>.{json,md}` (log major runs in `eval/results/legal/README.md`).

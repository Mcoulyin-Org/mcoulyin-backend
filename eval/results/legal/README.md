# Legal Eval Run History

Dated log of retrieval and end-to-end evaluation runs on the Algerian Legal Workbench.
Raw run artifacts (`*.json`, `*.md`) live in this directory (gitignored for heavy runs or
committed for milestone summaries); this table feeds the README approach note (10 pts).

Compare any two runs with:
```bash
uv run python -m eval.legal.compare eval/results/legal/<A>.json eval/results/legal/<B>.json
```

| Date (UTC) | Label | Split | Model / Stack | Hit@5 (FR / AR) | Gold (FR / AR) | Cit EM | Refusal R / False-Ref | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-10 | `p1-60q-lexical` | `all` (50 ans / 60 Q) | Lexical BM25 (`jo_build` v2, 28 issues / 6,862 passages) | 0.84 (0.75 / 0.923) | — | — | — | First real JO retrieval baseline (MRR@10 0.633, Recall@8 0.88) |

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
| *TBD* | `v1-baseline` | `dev` | *pending H4* | — | — | — | — | First run on indexed JO corpus |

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
| 2026-12-11 | `h4-full-lexical` | `all` (50 ans / 60 Q) | Lexical BM25 (H4 full corpus, 1,236 issues / 179,922 passages) | 0.68 (0.667 / 0.692) | — | — | — | Full-corpus lexical floor (MRR@10 0.417, Recall@8 0.74); text-level Hit@5 0.84, misses mostly wrong article of the right text |
| 2026-12-11 | `h4-full-hybrid-rerank` | `all` (50 ans / 60 Q) | Qdrant hybrid bge-m3 dense + BM25 sparse → mmarco-mMiniLMv2 rerank (H4 full corpus) | 0.92 (0.958 / 0.885) | — | — | — | Fused before rerank 0.88 (FR 0.958 / AR 0.808); MRR@10 0.791, Recall@8 0.96; median search 100 ms, rerank 578 ms (CPU) |
| 2026-12-11 | `h4-dev-main` | `dev` (41 ans / 49 Q) | H4 full index + mmarco + `google/gemma-4-31B` (ai-grid) | 0.902 | 0.90 / 0.857 | 0.829 | 1.00 / 0.122 | Baseline on full H4 index before #53; false refusals exceeded 0.10 threshold |
| 2026-12-11 | `h4-dev-after-53` | `dev` (41 ans / 49 Q) | H4 full index + mmarco + `google/gemma-4-31B` (#53: rescue fused top-5 + amended article citations) | 0.902 | 0.95 / 0.952 | 0.951 | 1.00 / 0.049 | MRR@10 0.814, must-not 0, lang 1.0; all thresholds green; remaining misses `qa_fr_037`, `qa_ar_025` |
| 2026-12-11 | `h4-dev-after-58` | `dev` (41 ans / 49 Q) | H4 full index + mmarco (`RERANK_TITLE=true`, #58) + `google/gemma-4-31B` | **0.976** | **1.00 / 0.952** | **0.976** | **1.00 / 0.024** | Recall@8 1.000, MRR@10 0.819; fixes `qa_fr_037`; `which_text` MRR 0.90 → 0.49 (answers stay 7/7); rerank ~25% slower (p50/p95 11.7 s / 16.4 s) |

## Reranker A/B on CPU (H4 Full Index, `dev` — 41 Answerable Q)

| Reranker | Hit@5 | MRR@10 | Median Latency (CPU) | Decision |
|---|---|---|---|---|
| `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | 0.902 | 0.814 | 2.1 s | **Kept** (fits 45-min run budget) |
| `BAAI/bge-reranker-v2-m3` | 0.951 | 0.871 | 11.4 s | Rejected (5.4× slower on CPU; too slow for 45-min window) |

## Agentic Workflows (H4 Full Index, `google/gemma-4-31B`)

| Date (UTC) | Workflow | Split / Set | Config | Recall / Coverage | Wall Time | Notes |
|---|---|---|---|---|---|---|
| 2026-12-11 | Document check (FR-6) | 8 fictional docs (4 FR / 4 AR, 28 planted defects) | `check.MAX_PASSAGES=24` | 21/28 (0.75) / 20/28 (0.71) | 380–440 s | Two runs; `doc_fr_03` 3/4, `doc_fr_02` 2/3 & 1/3 |
| 2026-12-11 | Document check (FR-6) | 8 fictional docs (4 FR / 4 AR, 28 planted defects) | `check.MAX_PASSAGES=32` (#73) | **23/28 (0.82)** | 432 s | `doc_fr_03` 4/4 (art. 76 found), `doc_fr_02` 3/3; kept at 32 passages |
| 2026-12-11 | Drafting (FR-7) | 6 dev briefs (34 expected obligations) | `draft.MAX_PASSAGES=24` (#73) | **16/34 (0.47)** | — | Beats 32 passages (13/34); kept at 24 passages |

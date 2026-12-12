# Qanun

Grounded answers, document checks and drafts on Algerian law (French and Arabic), every claim tied
to its text, article and Journal Officiel page. Plan: [PRD.md](PRD.md). Team rules: [CLAUDE.md](CLAUDE.md).

The only legal source is the Journal Officiel on [www.joradp.dz](https://www.joradp.dz), issues
dated 2020-01-01 → 2026-11-30 (French and Arabic editions). The model reads, translates and writes.
The law always comes from that collection.

## Run

```bash
uv sync --locked
./run tasks.json answers.json
uv run python scripts/validate_answers.py answers.json
```

`./run` runs from the repo root. It answers every task id once, in the task's language, and writes
`answers.json` (plus a trace per task). A refused task always has `citations: []`. The validator
checks the file against the brief's format before it is sent.

It needs the built collection (`make corpus`, see below) and an LLM set in `.env`
(`cp .env.example .env`). Without an LLM, every task is refused as "service unavailable" and the
file stays valid.

### Switching the model (AI gateway)

One setting picks the provider and the model for every LLM call (rewrite, agent, verifier):
`LLM_MODEL=<provider>/<model>`. Nothing else changes.

```bash
# The model we run with: Gemma 4 31B on ai-grid.io (OpenAI-compatible endpoint)
LLM_MODEL=openai/google/gemma-4-31B OPENAI_BASE_URL=https://app.ai-grid.io/v1 ./run tasks.json answers.json

# Other hosted providers
LLM_MODEL=gemini/gemini-3.5-flash-lite ./run tasks.json answers.json
LLM_MODEL=groq/openai/gpt-oss-120b ./run tasks.json answers.json
LLM_MODEL=openrouter/nvidia/nemotron-3-ultra-550b-a55b:free ./run tasks.json answers.json
LLM_MODEL=cloudflare/@cf/zai-org/glm-4.7-flash ./run tasks.json answers.json

# Local, no internet needed for generation (Ollama on http://localhost:11434)
LLM_MODEL=ollama/qwen3:8b ./run tasks.json answers.json
```

Keys go in `.env` (`OPENAI_API_KEYS`, `GEMINI_API_KEYS`, `GROQ_API_KEYS`, `OPENROUTER_API_KEYS`,
`CLOUDFLARE_ACCOUNTS`). Each provider takes a pool of keys with its own quota and cool-down. With
`LLM_MODEL` blank, calls go through the fallback chain in `LLM_PROVIDERS`. The run report names
the provider and model that served each call.

## Models and costs

| Role | Model | Where it runs | Cost |
|---|---|---|---|
| LLM (agent, rewrite, verifier) | `google/gemma-4-31B` via ai-grid.io (`LLM_MODEL=openai/google/gemma-4-31B`) | Hosted, OpenAI-compatible API | Free credits, $0 for our runs |
| LLM alternatives (gateway) | Gemini `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite`, Groq `openai/gpt-oss-120b` / `qwen/qwen3.8-27b`, Cloudflare Workers AI `@cf/zai-org/glm-4.7-flash`, OpenRouter `:free` models | Hosted | Free tiers, no card, $0 |
| LLM, local | Any Ollama model, e.g. `qwen3:8b` | Laptop | $0 |
| Embeddings | `BAAI/bge-m3` (dense) + BM25 (sparse) | Local, CPU (ONNX) | $0 |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (default, scores the text title with the passage). Optional: `BAAI/bge-reranker-v2-m3` via `RERANK_MODEL` | Local, CPU | $0 |
| OCR | Tesseract (`ara`, `fra`, `eng` data in `models/tessdata`, `TESSDATA_PREFIX`) | Local | $0 |
| Vector store | Qdrant | Local (Docker or in-memory) | $0 |

No paid API is used. `make models` downloads the local model files into `./models`.

**Rough LLM volume per run.** Each task has a hard cap on LLM calls: 5 for a question, 15 for a
document check, 15 for a draft. Output is capped at `LLM_MAX_OUTPUT_TOKENS=2500` per call, so the
longer drafts and check reports fit. A grounded prompt is about 2.5–4k tokens.

| Task | LLM calls (cap) | Prompt tokens | Output tokens |
|---|---|---|---|
| Question | ≤ 5 | ~10–20k | ~1–3k |
| Document check | ≤ 15 | ~40–60k | ~10–20k |
| Draft | ≤ 15 | ~40–60k | ~10–25k |
| Scenario tree node (UI) | 1 (first node 2, ≤ 3) | ~3–5k | ~0.2k |

**Scenario tree (web UI only, never in `./run`).** `POST /api/v1/interview/next` costs 1 LLM
call per question node; the first node also searches and adds the rewrite (or, for a brief, the
plan), so 2 calls; a dropped ungrounded reply adds 1 (cap 3 per node). A path is at most 6
questions. A path of 5 questions ending in a Q&A leaf is ≈ 10 calls (6 for the questions, up to
5 for the leaf); a draft or check leaf adds up to 15 instead. Going back to a node already seen
costs nothing: grounded steps are cached in memory by root, path, language and corpus
(`INTERVIEW_CACHE_SIZE`, default 1024; `INTERVIEW_CACHE_TTL_S`, default 3600).

A 60-task file with a third of each kind stays under ~2.5M prompt and ~0.6M output tokens. These
figures are ceilings from the call caps. That costs $0 on ai-grid's free credits. At a typical
paid price for a ~30B open model (well under $1 per million tokens), the run would cost under $3.

## Approach

**Collection.** `scripts/jo_scrape.py` downloads every French and Arabic issue from 2020-01-01 to
2026-11-30 (≤ 4 concurrent requests, resumable). Each PDF is parsed (text layer, Tesseract OCR as
fallback) and the Arabic is normalized (NFKC, bidi marks and tatweel removed, ASCII digits in
metadata). A legal chunker splits each issue into texts, then articles, then parts, and cross-checks
the issue's summary (sommaire). The full build used for the numbers below had 1,236 issues and 179,922 passages
(the `h4-full-lexical` row of [eval/results/legal/README.md](eval/results/legal/README.md)). Each passage
keeps its text type and number, article, issue, page and joradp.dz URL. Passage IDs look like
`f2020001.dex-19-379.art5.0`.

**Retrieval.** Hybrid search in Qdrant: bge-m3 dense vectors plus BM25 sparse vectors, fused, then
reranked by a cross-encoder that also reads the text title. Retrieval is local. Swapping the LLM
leaves it unchanged.

**Agents** (plain Python, no framework, one entry point `agent.solve(task)` shared by `./run` and the UI):
- *Question:* rewrite → retrieve → answer from the passages → verify each claim against its passage.
  It refuses outside Algerian law or the time window, or when no passage states the fact. A partial
  answer is preferred to a false refusal.
- *Document check:* read (OCR if needed) → classify → plan the applicable rules → check each clause
  (satisfied / contradicted / missing) → propose a grounded fix → drop findings the article does not support.
- *Draft:* extract the brief's parameters and pick a document template (its usual sections and
  search topics) → retrieve the obligations: the search reads the brief's own text, the planned
  queries and the template's topics, then searches again inside the text the brief falls under →
  write the whole draft in one call → self-check it with the document-check loop and revise once
  if the check finds problems. Missing parties, amounts and dates stay as placeholders.

**Citations come from metadata, never from the model.** The model only picks `[S#]` labels. The code
writes `citation_text`, `article` and `passage_id` from the passage. An article number the model
types itself is impossible by construction.

### Numbers

Retrieval on our labelled set (`eval/legal/`, 50 answerable questions out of 60, FR + AR). Full
history in [eval/results/legal/README.md](eval/results/legal/README.md).

| Run (full collection) | Hit@5 | FR / AR | Recall@8 | MRR@10 |
|---|---|---|---|---|
| BM25 only | 0.68 | 0.667 / 0.692 | 0.74 | 0.42 |
| Hybrid bge-m3 + BM25 → rerank | 0.92 | 0.958 / 0.885 | 0.96 | 0.79 |
| + ASCII digits in Arabic text | 0.94 | 0.958 / 0.923 | 0.98 | 0.79 |

Hybrid search plus reranking lifts Hit@5 from 0.68 to 0.94. Normalizing Arabic digits closes most
of the French/Arabic gap (Hit@5 gap 0.07 → 0.04). The amendment and cross-lingual slices reach
Hit@5 1.0. Median search takes 100 ms and the rerank 578 ms on CPU.

End to end on the dev split (full collection, `google/gemma-4-31B`, scored by
`eval.legal.score`):

| Flow | Result |
|---|---|
| Questions (41 answerable / 49) | Gold passage FR 1.00 / AR 0.952, citation exact match 0.976, refusal recall 1.00, false refusals 0.024 |
| 24 new dev questions (#84) | Gold passage 18/19, citation exact match 17/19, refusals 5/5 |
| Document check (8 fictional documents, 29 planted defects) | 23/29 found with the expected article, 26/29 counting a valid amending or implementing text |
| Drafts (6 dev briefs, 34 expected obligations) | 14/34 → 19/34 expected articles cited after the brief-text search (#90) and the templates (#87) |

False refusals fell from 0.122 to 0.024 between the first full-collection run and the current one.
Test-split numbers are added after P3's planned run.

**Known limit.** Codes enacted before 2020 are out of the collection. Only their 2020+ amendments are
in. We answer from the amending text when it states the rule, and refuse otherwise.

## Development

```bash
uv sync --locked
make check        # lock check, ruff, fast tests
make models       # local model files into ./models
make corpus       # scrape → build passages → index (hours, resumable)
make dev          # API on http://localhost:8000 (the UI lives in the qanun-frontend repo)
```

Eval:

```bash
uv run python -m eval.legal.build_tasks          # tasks_dev.json + tasks_test.json from the labels
uv run python -m eval.legal.run_retrieval --label <name>
./run eval/legal/tasks_dev.json out/dev.json --record eval/legal/recordings
uv run python -m eval.legal.score out/dev.json
./run eval/legal/tasks_dev.json out/dev.json --replay eval/legal/recordings --no-resume  # re-score, no quota
```

All demo data, test documents and briefs are fictional. Parts of the ingestion, retrieval and LLM
gateway code come from earlier work by team members, relicensed under Apache-2.0 by their authors.

## License

[Apache-2.0](LICENSE)

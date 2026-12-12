# Qanun

Grounded answers, document checks and drafts on Algerian law (French and Arabic), every claim tied
to its text, article and Journal Officiel page.

**Solution document (PDF) and demo video:** [Google Drive folder](https://drive.google.com/drive/folders/1m_iiCuJItcVSenFOx61BDVIEjEoD9GYy) ·
**Web UI:** [qanun-frontend](https://github.com/Mcoulyin-Org/qanun-frontend) · Plan: [PRD.md](PRD.md)

## The problem

Algerian law changes through the Journal Officiel: thousands of decrees, orders and amendments a
year, each issue a PDF in French and in Arabic. To answer "how long is the probation period for
this public contract?" or "does my auto-entrepreneur contract meet the 2022 rules?", you have to
know which text applies, find the right issue, read the article, and check whether a later text
amended it. Lawyers do this by hand. Small businesses, auto-entrepreneurs, start-up founders and
citizens usually can't, so they rely on hearsay, or on general chatbots that invent article
numbers.

**Who it is for:** people who need to act on Algerian law without being lawyers (founders,
auto-entrepreneurs, small importers, public-procurement bidders), and the lawyers and advisers who
serve them and need the source fast.

**What Qanun does:** it answers a question, checks a document clause by clause, or drafts a new
document from a brief, in French or Arabic. Every claim cites a text and an article, and the
gazette page is one click away. When the collection doesn't state the fact, it says so instead of
guessing.

The only legal source is the Journal Officiel on [www.joradp.dz](https://www.joradp.dz), issues
dated 2020-01-01 → 2026-11-30 (French and Arabic editions). The model reads, translates and writes.
The law always comes from that collection.

## Quick start

Prerequisites: Linux or macOS, Python 3.12 with [uv](https://docs.astral.sh/uv/), Docker (for
Qdrant), ~4 GB of disk for the models and the index. No GPU needed.

```bash
uv sync --locked                    # install
cp .env.example .env                # then set LLM_MODEL and its key (see "Switching the model")
make models                         # local embedding, reranker and OCR files into ./models
docker compose up -d qdrant         # vector store on localhost:6333
QDRANT_URL=http://localhost:6333 make fetch-index   # prebuilt index from our GitHub Release (~10 min, CPU)
```

The release (`h4.2-corpus-layout`: passages, bge-m3 vectors and `SHA256SUMS`, no PDFs) saves the
hours `make corpus` takes to rebuild it from joradp.dz.

**Test the core flow** with one question:

```bash
cat > /tmp/q.json <<'EOF'
[{"id": "q1", "question": "Qui peut obtenir le statut d'auto-entrepreneur ?"}]
EOF
./run /tmp/q.json /tmp/a.json && cat /tmp/a.json
```

The answer comes with `citations` (text + article) and `passages` (IDs). Open any passage with
`make dev` and `GET http://localhost:8000/api/v1/passages/<passage_id>`, which also links the
gazette page.

## Run

```bash
uv sync --locked
./run tasks.json answers.json
uv run python scripts/validate_answers.py answers.json
```

`./run` runs from the repo root. It answers every task id once, in the task's language, and writes
`answers.json` (plus a trace per task). A refused task always has `citations: []`. The validator
checks the file against the brief's format before it is sent.

It needs the index (Quick start, or `make corpus` to rebuild it) and an LLM set in `.env`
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

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Collection (offline, make corpus or make fetch-index)"]
        JO["joradp.dz<br/>JO PDFs FR + AR<br/>2020 → 2026-11"] --> P["Parse + OCR<br/>normalize Arabic"]
        P --> C["Legal chunker<br/>text → article → part"]
        C --> IDX[("Qdrant<br/>bge-m3 dense + BM25")]
    end
    subgraph Online["Per task"]
        IN["./run tasks.json<br/>or web UI (FastAPI)"] --> S["agent.solve(task)"]
        S --> R["Hybrid search<br/>+ cross-encoder rerank"]
        R --> IDX
        S --> GW["LLM gateway<br/>LLM_MODEL=provider/model"]
        GW --> LLM["Hosted API<br/>or local Ollama"]
        S --> V["Verifier<br/>claim vs passage"]
        V --> OUT["answers.json / UI<br/>citations from passage metadata"]
    end
```

- `scripts/jo_*.py` and `src/workbench/ingest/`: scrape, parse, chunk, index.
- `src/workbench/retrieval/`: hybrid search and reranking (local, no LLM).
- `src/workbench/agent/`: the question, document-check and draft agents behind `agent.solve`,
  their call budgets and the verifier. [TRACES.md](src/workbench/agent/TRACES.md) documents a trace.
- `src/workbench/llm/`: the gateway. Every LLM call goes through it.
- `src/workbench/runner/` and `./run`: the task-file runner (workers, deadline watchdog, retries,
  always-valid output).
- `src/workbench/api/`: the HTTP API the web UI uses, including the passage permalink.
- `eval/legal/`: labelled questions, documents and briefs, and the scorer.

## Privacy and security

- **Fictional data only.** Every demo, test document and brief in this repo is invented. No real
  names, IDs or contracts.
- **What leaves the machine.** Retrieval, embeddings, reranking and OCR run locally. The LLM call
  sends the question, the retrieved passages and, for a document check, the document's text to
  the provider in `LLM_MODEL`. For confidential documents, use a local model
  (`LLM_MODEL=ollama/...`) so nothing leaves the laptop.
- **Uploads are not kept.** A document uploaded through the UI goes to a temporary folder that is
  deleted when its task ends. Uploads are capped at `TASK_UPLOAD_MAX_MB` (20 MB).
- **Logs.** The code never logs document text, user documents or API keys. Traces record steps,
  passage IDs and timings.
- **API access.** User routes (tasks, chat, feedback) need `Authorization: Bearer <API_KEY>`,
  compared in constant time. Admin routes need a separate key. Chat is rate-limited per client.
  CORS allows only the origins in `CORS_ORIGINS`. The passage and gazette routes are public reads
  of published law.
- **Keys** live in `.env`, never in code. The `.env` committed for judging holds one dedicated key
  with a spending cap, revoked after judging.
- **Answer safety.** Citations are written from passage metadata, never typed by the model. A
  verifier drops claims the cited passage doesn't support. The agent refuses outside Algerian law
  or the time window. Qanun is an aid to read the law, not legal advice.

## Technology choices

| Part | Choice | Open source? | Why |
|---|---|---|---|
| Language, packaging | Python 3.12, uv | Yes | Team's stack, reproducible lock file |
| API | FastAPI | Yes | Async, streaming for the UI |
| Vector store | Qdrant | Yes (Apache-2.0), self-hosted | Dense + sparse vectors in one query |
| Embeddings | BAAI/bge-m3 | Yes (MIT), local | Strong on Arabic and French in one model |
| Reranker | mmarco mMiniLMv2 cross-encoder | Yes (Apache-2.0), local | Multilingual, ~0.6 s per query on CPU (bge reranker was 5× slower) |
| OCR | Tesseract | Yes (Apache-2.0), local | Some pages have no usable text layer |
| LLM | Gemma 4 31B on ai-grid.io | Open weights, **hosted by a third party** | Good French and Arabic, free credits. The gateway swaps it for any hosted or local model with one setting |
| Web UI | React + Vite ([qanun-frontend](https://github.com/Mcoulyin-Org/qanun-frontend)) | Yes | |

The one third-party dependency at run time is the hosted LLM. Everything else runs on the laptop,
and the LLM can run locally too through Ollama. No agent framework: plain Python, so every LLM
call is explicit and capped.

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

## Folder structure

```
run                     the run command: ./run tasks.json answers.json
src/workbench/          the application package (agents, retrieval, LLM gateway, runner, API)
scripts/                collection build (jo_*.py), index fetch, answer validator, model download
eval/legal/             labelled Q&A, documents and briefs, scorer; files/ holds the test documents
eval/results/legal/     result summaries quoted in this README
tests/                  pytest suite (make check runs the fast part)
PRD.md                  the plan, decisions and their dates
```

## Team and credits

Team **Mcoulyin**, DevFest Algiers 2026:

| Member | Part |
|---|---|
| [nisbenz](https://github.com/nisbenz) | Collection: scraping, parsing, chunking, Arabic quality |
| [rmz-24](https://github.com/rmz-24) | Agents: question, document check, drafting, verifier |
| [abdelrzz9](https://github.com/abdelrzz9) | Runner, evaluation, LLM gateway |
| [AnisCHD](https://github.com/AnisCHD) | Web UI, API, documentation, pitch |

**External code, data and tools.** Legal data: only the Journal Officiel from www.joradp.dz.
Models: listed under [Models and costs](#models-and-costs), with their sources. Parts of the
ingestion, retrieval and LLM gateway code come from earlier work by team members, relicensed under
Apache-2.0 by their authors. Libraries are listed in `pyproject.toml`. All demo data, test
documents and briefs are fictional.

## License

[Apache-2.0](LICENSE)

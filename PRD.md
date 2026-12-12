# PRD: Algerian Legal Workbench (DevFest Algiers 2026)

| | |
|---|---|
| Challenge | "Algerian Legal Workbench", GDG Algiers, brief V4 (author: Chamel Nadir Bouacha) |
| Kickoff | Thu 10 Dec 2026, 20:00 |
| Coding stops | Sat 12 Dec 2026, 12:00. Then the task file arrives and we have **45 min** to send back `answers.json` |
| Team | 4 people, onsite |
| Repositories | Back-end, run command, corpus scripts and API: this repo. Web UI: [Mcoulyin-Org/qanun-frontend](https://github.com/Mcoulyin-Org/qanun-frontend) (2026-12-11, whole team). Its stack, build and dependencies live there |
| Starting point | Our existing multilingual RAG back-end, imported into this repo as the `workbench` package (`src/workbench/`). Module paths below are relative to `src/workbench/` |
| Product name | **Qanun** (chosen 2026-12-11). Mcoulyin is the team's name, not the product's. The internal package stays `workbench` forever. The display name lives in one setting (`APP_NAME`, see §5) |
| Rule of thumb | **Correctness and verifiability over feature count.** The brief says it too: "a workflow that is right beats three that are not." |

---

## 1. Goal and scoring

**What we build:** a workbench that (1) answers questions about Algerian law in French and Arabic,
(2) checks a user's document against the law (what's missing, what's non-compliant, each with an
article and a fix), and (3) drafts documents from a brief, with every obligation sourced. Every
claim is tied to **(text type + number, article)** from the Journal Officiel (JO) 2020-01-01 →
2026-11-30, and the gazette page is one click away.

**Hard constraints from the brief:**
- Only source: `www.joradp.dz`. No older issues, no consolidated texts, no other dataset or legal database.
- "A general LLM may read, translate, rewrite or write, but the legal content of an answer must come from the team's own collection."
- Answers are judged against the JO as published up to **30 Nov 2026**.
- Public repo under **MIT or Apache-2.0** when coding stops. Push the rebuild scripts, **not the PDFs**.
- (2026-12-11, organizers) Questions about a pre-2020 law are answered only from texts inside the window (Q11). The jury would rather get our prebuilt index plus its setup steps than rebuild it (Q4).
- README: names the run command, lists every model and paid API with rough cost, and includes a one-page approach note.
- "An answer file that does not parse scores zero."
- Fictional documents only. No real personal data.

### 1.1 Rubric (210 pts) mapped to features

| Criterion | Pts | Jury | What earns it (our features) |
|---|---|---|---|
| Question round: answers | 45 | Tech | FR-3 grounded Q&A, FR-5 refusal policy, FR-1/2 a complete, well-chunked corpus |
| Question round: citations | 15 | Tech | FR-2 metadata (type, number, article), FR-4 citation format, citation verifier |
| Agentic workflow | 40 | Tech | FR-6 check, FR-7 draft (multi-step, visible trace, right findings and articles). **Also the tie-breaker** |
| Your collection | 20 | Tech | FR-1 scraper + manifest + completeness report, FR-2 sommaire cross-check |
| French and Arabic | 15 | Pres | Arabic extraction fixes (§7), answers in the question's language, FR↔AR article linking |
| Interface and proof | 15 | Pres | FR-9 UI: click a citation → passage → gazette PDF at the page |
| Innovation | 10 | Pres | FR↔AR side-by-side article view, amendment trail ("modified by …"), plain-language summary on top of the grounded answer |
| Method and evidence | 10 | Tech | §6 eval set + numbers in the README approach note |
| Code quality and README | 10 | Tech | Reused, tested codebase; `make check`; reproducible run |
| Final deliverables | 30 | Pres | (2026-12-11 announcement) A PDF (Problem Scoping, Existing Solutions, What's New, Impact Model, Let's Launch), a demo video (hacker guide), an 8-min pitch (5 min talk + 3 min questions; P4 owns it and names the speaker, run-through Sat 10:00). Every deliverable publicly accessible. Due Sat 12:00, no delay. The team lead submits, once |
| **Bonus: AI gateway** | +10 | Tech | FR-10: one setting switches provider + model, hosted + local (Ollama), both shown in the README |

> 100 of 210 pts (answers 45 + citations 15 + agentic 40) are scored on an unseen task file. A
> schema-valid `answers.json` produced on time is the floor everything else stands on.

### 1.2 Formats copied exactly from the brief

**Task file (input):**
> a JSON list. Each task is a question, a document with an instruction, or a brief. Documents sit
> in a files/ folder next to the task file, as PDF or Word files. A sample task file, samples.json,
> is shared at kickoff.

```json
[
  {"id": "q01", "question": "…"},
  {"id": "d01", "document": "files/d01.pdf", "instruction": "…"},
  {"id": "b01", "brief": "…", "instruction": "…"}
]
```

**Answer file (output):**
> a JSON list, one object per task. answer holds the answer, the findings on the document, or the
> draft. refused is true when the workbench declines the task. citations lists the text (its type
> and number) and the article each answer relies on. passages lists the IDs of the pieces of the
> team's own collection the answer used.

```json
[
  {
    "id": "q01",
    "answer": "…",
    "refused": false,
    "citations": [{"text": "…", "article": "…"}],
    "passages": ["…"]
  }
]
```

**Submission rules:** "answer every task id once, in the language of the task. To decline, set
refused to true and leave citations empty."

**Run command:** "one command, named in the README, of the form run tasks.json answers.json. It
runs from the root of the repository on the team's own laptop […] Internet and the team's model
APIs are available."

**Checks the jury may run:** "the technical jury may ask the team to open any passages ID." "The
technical jury re-runs the code, with the models the README names, and checks that it produces
what the team sent." "The technical jury may re-run the task file with a model the team did not
choose" (gateway).

---

## 2. What the existing back-end gives us (checked against the code)

### 2.1 Corrections to what we assumed

| Assumption | What the code actually does |
|---|---|
| "Page numbers on chunks" | **Partly true.** `ingest/models.Chunk` has `page_start`/`page_end` and they reach the Qdrant payload (`pipeline._payload`), but the retrieval boundary model `schemas.Chunk` is only `chunk_id, doc_id, title, text, score`. **Pages are dropped before the answer layer.** Needs extending. |
| "Provider chain incl. local model" | The app chain (`llm/providers.py`) is **Gemini, Groq, Cloudflare, OpenRouter only**. Ollama exists **only in the eval harness** (`eval/e2e/generator.OllamaClient`, `eval/bench_models.py --llm ollama`). |
| "One setting switches the model" | No. The order is `LLM_PROVIDERS`, the models are per-provider `*_MODEL` vars, and the rewrite has its own chain (`for_rewrite`). Not the "one setting" the bonus wants. |
| Chunker "splits on markdown headings" | True: headings → paragraphs → sentences → words, ~300 **granite** tokens, small sections merged. Gazette PDFs have no markdown headings, so in practice it chunks **by size and ignores articles**. |
| NOT_FOUND refusals | True, and the model makes the call: a reply starting with `NOT_FOUND` → `grounded=false`, no sources. The relevance gate is **off by default** (`GATE_THRESHOLD` unset). |
| Query rewrite FR/EN/AR | True (`llm/rewrite.py`): one JSON call → `lang`, standalone `query`, `fr`/`en`/`ar`. Each translation adds a dense arm over its own language's chunks. |
| Hybrid retrieval | True: bge-m3 int8 ONNX dense + fastembed BM25 sparse in Qdrant, RRF, mmarco cross-encoder on the top 10 → top 5. Reranker max **512 tokens**, so long articles get truncated. |
| Citations | `answer.build` rewrites `[S1]` labels into **document titles**. No article, no passage ID. |
| "No agent loop" | True, and a fixed design decision: "at most 2 LLM calls per question". **We drop that rule** for this challenge. |
| Prompt | Hard-coded persona from the previous use case (`llm/prompts.py`). Must be rewritten. |
| Runtime | FastAPI + Qdrant **server** in docker compose. Tests and eval use `AsyncQdrantClient(":memory:")`. qdrant-client's on-disk local mode is an option for a Docker-free run. |
| Embedding speed | Measured earlier: **~6.3 chunks/s at 300 tokens on 4 threads**, one sequence per `session.run` on purpose (int8 batch drift). |
| LICENSE | None in the repo. Confirmed missing. |

### 2.2 Reuse map

| Module | Decision | Why |
|---|---|---|
| `ingest/sniff.py`, `parse.py`, `ocr.py`, `deskew.py` | **Keep** | Magic-byte sniffing, xberg + Tesseract (ara/fra/eng) with per-page text. Reused for gazette PDFs **and** for user documents in check tasks (`files/*.pdf|docx`). |
| `ingest/preprocess.py`, `text/normalize.py` | **Extend** | Add an Arabic gazette cleanup pass: NFKC for presentation forms (U+FB50–FEFF), strip bidi marks (U+202A–202E), collapse spaced tatweel (`ـ ـ ـ`), Arabic-Indic digits → ASCII, fix reversed text numbers (see §7). |
| `ingest/sections.py` | **Extend** | Keep page tracking and `strip_repeated_lines` (removes running headers like "JOURNAL OFFICIEL … N° 01"). Add a gazette path that cuts on text headers instead of markdown. |
| `ingest/chunk.py` | **Replace for gazette** (keep for user docs) | New `ingest/legal_chunk.py`: issue → texts → articles → parts. Reuse its size-splitting helpers (`_LEVELS`, sentence splitter) for over-long articles. |
| `ingest/pipeline.py`, `identity.py`, `docstore.py` | **Extend** | Add the passage payload (§4.1). Point id = `uuid5(NS, passage_id)`. Bump `SCHEMA_VERSION`. Add a bulk path that indexes JSONL passages without going through `ingest_file` per upload. |
| `retrieval/embed.py`, `store.py`, `search.py`, `rerank.py`, `query.py` | **Keep** | Proven hybrid stack (hit@5 0.971 on the earlier eval set). Add payload filters (`language`, `text_type`, `text_key`, `issue_date`) and return the full payload. |
| `retrieval/backend.py`, `schemas.Chunk`/`Retrieval` | **Extend** | Carry the passage fields (pages, article, text_key, passage_id) through to the answer layer. |
| `retrieval/gate.py` | **Keep, off** | Same reasoning as before: refusing is the LLM's job. Re-calibrate only if time allows. |
| `llm/client.py`, `quota.py`, `providers.py` | **Extend** | Add an `ollama` provider (OpenAI-compatible base URL) and a single `LLM_MODEL=<provider>/<model>` override (FR-10). Keep quota and 429 classification. |
| `llm/rewrite.py` | **Keep** | FR/AR cross-lingual retrieval is the core of the 15 pts. Prompt tweak: legal vocabulary. |
| `llm/prompts.py` | **Replace** | New legal prompts: Q&A, check, draft, verifier. Same labelling and untrusted-fence approach. |
| `answer.py` | **Extend** | Keep label parsing, NOT_FOUND, leak check. Change rendering: `[S1]` → `(Décret exécutif n° 19-379, art. 5)` + passage IDs, not titles. |
| `answer_cache.py` | **Keep, off during the run** | Reproducibility: the jury re-runs the run command. |
| `api/*`, `main.py` | **Extend** | Add `/api/v1/ask`, `/check`, `/draft` (streaming the agent trace), `/passages/{id}`, `/gazette/{issue}.pdf`. Drop admin upload for the corpus. Keep auth optional locally. |
| `conversation.py`, `rate_limit.py`, `api/feedback.py` | **Keep as-is** | Cheap to leave. Not on the critical path. |
| `ingest/web.py`, `url_guard.py` | **Keep, unused** | Not needed. joradp PDFs are fetched by the scraper. |
| `eval/metrics.py`, `eval/e2e/*` | **Extend** | Reuse `fold`, `is_hit`, `hit_at`, `mrr_at`, recording generator, report. Labels move from "doc topic + evidence" to "text_key + article + evidence" (§6). |
| `eval/questions.jsonl`, `eval/corpus.json`, `eval/e2e/cases*.jsonl` | **Replace** | Data from the previous use case, irrelevant here. |
| `scripts/*`, `Makefile`, Docker | **Extend** | New `scripts/jo_scrape.py`, `jo_build.py`, `jo_index.py`. Add a `run` entry point. |
| — | **New** | `agent/` (check, draft, Q&A loop, verifier), `runner/` (run command), `LICENSE`. The web UI is new too, in the front-end repo (FR-9). |

---

## 3. Functional requirements

Priority: **P0** = without it we score ~0 on a rubric line. **P1** = needed for full points. **P2** = only if time is left.

### FR-1 Corpus collection and rebuild (P0)

- `scripts/jo_scrape.py` downloads **both editions**, 2020→2026:
  `https://www.joradp.dz/FTP/JO-FRANCAIS/{YYYY}/F{YYYY}{NNN}.pdf` and
  `https://www.joradp.dz/FTP/JO-ARABE/{YYYY}/A{YYYY}{NNN}.pdf`
  (pattern checked on 10 Dec 2026: `F2020001`, `A2020001` and `F2026080` all return 200 `application/pdf`).
- Enumerate `NNN` from 001 upward and stop after a run of 404s. Cross-check the count against the
  site's own issue listing if one can be scraped.
- Keep only issues **dated ≤ 2026-11-30**, using the date parsed from page 1, not the file number.
- Polite: ≤ 4 concurrent requests, retries with backoff, resumable, sha256 per file.
- Writes `data/manifest.jsonl`: `{edition, year, issue, url, sha256, bytes, pages, issue_date, downloaded_at, status}`.
- The collection report is two files (2026-12-11: replaces the planned `jo_report.py` →
  `data/collection_report.md`). `make verify` (`scripts/jo_verify.py`) → `data/verify/report.md`:
  sizes, numbering gaps, FR/AR parity, dates, reading direction, article and number order against
  the French twin, OCR agreement. `make build` (`scripts/jo_build.py`) → `data/passages/build_report.md`:
  passages per edition, pages recovered by OCR, sommaire entries not matched to a text (FR-2), twin linkage.
- `make corpus` = scrape → parse → chunk → index. `data/` (PDFs, JSONL) is gitignored.
- (2026-12-11, Q4) The jury gets the prebuilt index the way we already share it between laptops
  (releases `h4-corpus-bge-m3`, `h4.1-corpus-amounts`): a GitHub Release with `passages_full.tar.gz`,
  the bge-m3 `.npy` vectors tar and `SHA256SUMS`. No PDFs, nothing committed to git, each asset well
  under the 2 GiB cap (h4.1: 40 MB + 377 MB). No Qdrant `.snapshot`: it only restores into a running
  server, and the cached vectors already make loading take ~2–3 min on CPU.
  `make fetch-index` (planned, P3) downloads the release named in the Makefile, checks
  `SHA256SUMS`, extracts into `data/`, starts the compose Qdrant with 6333 published on localhost
  (the setup dry run #1 used), and loads it with `jo_index.py --from-cache --qdrant-url
  http://localhost:6333`. The README run path is `make models && make fetch-index && ./run
  tasks.json answers.json`. `make corpus` stays the full rebuild. P1 cuts the final release right
  after the freeze.

**Acceptance:**
- [ ] A fresh clone + `make corpus` rebuilds the same manifest (same sha256 set) and the same passage IDs.
- [ ] The report shows, for every year 2020–2026, FR count = AR count, or lists the exact missing issues.
- [ ] A fresh clone + `make models && make fetch-index` checks the sums and loads the release, the collection's passage IDs match `data/passages`, and `./run samples.json` gives a file `validate_answers.py` accepts.
- [ ] No file dated after 2026-11-30 and none before 2020-01-01 in the index.
- [ ] Re-running the scraper downloads 0 new files (idempotent).

### FR-2 Legal-aware chunking and metadata (P0)

Pipeline per issue: pages (xberg, OCR only for pages without text) → cleanup (§7) → strip running
headers → **split into texts** → **split each text into articles** → split over-long articles
into parts (~400 tokens, reusing the old splitters) → passages (§4.1).

- **Text boundaries** (start of a line, FR / AR):
  `Loi (organique) n°`, `Ordonnance n°`, `Décret présidentiel n°`, `Décret exécutif n°`,
  `Arrêté (interministériel)`, `Décision`, `Avis`, `Rectificatif` /
  `قانون (عضوي) رقم`, `أمر رقم`, `مرسوم رئاسي رقم`, `مرسوم تنفيذي رقم`, `قرار (وزاري مشترك)`, `مقرر`, `رأي`, `استدراك`.
  Unnumbered texts (e.g. individual-decision decrees) are kept with `text_number = null`.
- **Article boundaries:** `Art. N. —`, `Article N`, `Article 1er`, `Art. N bis|ter` / `المادة N`, `المادة الأولى`, `المادة N مكرر`.
  The visas/preamble ("Vu …", "Le Président de la République, … Décrète :" / "بمقتضى …") becomes article `null`, key `pre`.
- **Sommaire cross-check:** page 1–2 lists each text with its page. Every sommaire entry must
  match a detected text start within ±1 page. Mismatches go to the report. This is our main
  trust metric for "Your collection".
- **FR↔AR link:** the same text has the same `text_key` in both editions (e.g. `dex-19-379`).
  This gives side-by-side articles and lets an Arabic question cite an article first found in French.
- **Amendments (P1):** detect "modifiant et complétant …", "les dispositions de l'article X de la loi n° … sont modifiées" / "يعدل ويتمم" → `amends: [text_key]`.

**Acceptance:**
- [ ] Golden test on 5 hand-checked issues (≥ 2 AR): ≥ 95% of articles detected with the right `text_key` + `article`; ≤ 1 false split per issue.
- [ ] Over the whole corpus: sommaire match rate ≥ 90% FR and ≥ 85% AR (targets, to revise after the first full run).
- [ ] Every passage validates against the §4.1 pydantic model. Passage IDs are unique and identical across two builds.
- [ ] `F2020001.pdf` → `dex-19-379` art. 5 is found, with `page_start = 8` (verified by hand, see §7).

### FR-3 Grounded Q&A, FR + AR (P0)

Flow: detect language → rewrite (FR/AR/EN query + optional filters: text type/number when named)
→ hybrid retrieve top 30 → rerank → top 8 passages, **expanded to whole articles** → answer
prompt (the passages are the only legal source, cite with `[S#]`) → **verifier** (each `[S#]`
claim is supported by its passage, else drop or refuse) → render.

- Answer in the task's language. An Arabic question can use French passages, but the answer is in
  Arabic and citations use the Arabic form of the text name (via the FR↔AR link).
- When a question names a text ("selon la loi n° 23-12 …"), filter on `text_key` first.
- Amendment-aware: if a retrieved article has a later amending text in the corpus, retrieve that
  too and answer from the latest version, citing both.
- Bounded loop: ≤ 3 retrieval rounds (the agent may reformulate), ≤ 5 LLM calls per question.

**Acceptance:**
- [ ] On our test set (§6): answer correctness ≥ 70% FR and ≥ 60% AR at first full run, rising over the weekend.
- [ ] 100% of non-refused answers have ≥ 1 citation and ≥ 1 passage ID that exists in the index.
- [ ] Answer language = question language on 100% of the test set.

### FR-4 Citation format (P0)

- `citations[].text` = **text type + number**, in the task's language, canonical spelling:
  `"Loi n° 23-12"`, `"Ordonnance n° 21-09"`, `"Décret exécutif n° 19-379"` /
  `"القانون رقم 23-12"`, `"الأمر رقم 21-09"`, `"المرسوم التنفيذي رقم 19-379"`.
  Unnumbered texts: type + date (`"Arrêté du 12 mars 2023"`).
- `citations[].article` = the article number as a string: `"5"`, `"1"` (for 1er / الأولى), `"12 bis"`. No "Art." prefix.
  *(Our default until the organizers answer Open Question Q3.)*
- `passages` = passage IDs (§4.3) actually used, in order of use, deduplicated.
- The app writes citations from passage metadata. **The model never types a text number or an article.**
- In the human-readable `answer`, inline references look like `(Décret exécutif n° 19-379, art. 5)`.

**Acceptance:**
- [ ] Each `citations` entry maps to ≥ 1 passage in `passages` with the same `text_key` + `article`.
- [ ] Citation exact-match on our test set ≥ 60% (text and article both right).

### FR-5 Refusal policy (P0)

Refuse (`refused: true`, `citations: []`, `passages: []`, short reason in `answer` in the task language) when:
1. The question is not about Algerian law (general knowledge, other countries, chit-chat).
2. It needs texts outside the window: pre-2020 texts not modified since 2020, consolidated codes as such.
3. After the full retrieval budget, no passage states the asked fact (model returns `NOT_FOUND` and the verifier agrees).
4. It asks for something unsafe or for real personal data.

Do **not** refuse when a partial answer is supported: answer the supported part and say what the
corpus does not cover. False refusals cost answer points, so we track them separately.

**Acceptance:**
- [ ] Our test set's unanswerable slice: refusal rate ≥ 80%. Answerable slice: false-refusal rate ≤ 10%.
- [ ] Refused records always have `citations == []` (schema check in the runner).

### FR-6 Agentic document check (P0)

Input: `{document: "files/dXX.pdf|docx", instruction}`. Explicit plan → act → verify loop, plain Python, no framework:

1. **Read:** parse with the existing ingest (OCR if needed). Split into numbered clauses with their location.
2. **Classify:** document type + governing domain (e.g. employment contract → labour law texts), as JSON.
3. **Plan:** search the corpus for the rules that apply. Produce a checklist of requirements,
   **each tied to a passage** (mandatory clauses, limits, deadlines, forbidden terms).
4. **Check each requirement** against the clauses (ContractNLI-style: `satisfied | contradicted | missing`), with the clause quote.
5. **Fix:** for each `contradicted`/`missing` item, propose replacement text grounded in the article.
6. **Verify:** drop findings whose article does not support them. Re-retrieve once if the support is weak.
7. **Render:** `answer` = numbered findings (`[MANQUANT|NON CONFORME] issue — article — fix`) in the task language. `citations`/`passages` = union of the findings' sources.

Every step's input, output, tool calls and timing go to a **trace** (JSON), shown in the UI and saved next to the answers file.

**Acceptance:**
- [ ] On 8 fictional test documents with planted defects (§6): finding recall ≥ 60%, precision ≥ 70%, right article on ≥ 60% of true findings.
- [ ] Every finding has an article and a fix. Zero findings cite a passage that does not exist.
- [ ] ≤ 15 LLM calls and ≤ 3 min per document at run time.

### FR-7 Agentic drafting (P0)

Input: `{brief, instruction}`.
1. Extract the parameters (document type, parties, key facts, language) and list what's missing (assumptions stated, not invented).
2. Retrieve the applicable rules → obligation checklist with passages.
3. Draft section by section. Each obligation sentence ends with its source `(texte, art.)`.
4. Self-check: run FR-6 steps 4–6 on the draft. Fix what fails, at most once.
5. Output the draft (Markdown) + `citations` + `passages`. Placeholders like `[NOM DE L'EMPLOYEUR]` for unknown facts. No fictional personal data presented as real.

**Acceptance:**
- [ ] On 8 test briefs: every obligation sentence carries a source. FR-6 run on our own draft returns 0 `contradicted` findings on ≥ 6/8.
- [ ] Usable output: a human reviewer rates ≥ 6/8 drafts "usable with light edits".

### FR-8 Run command (P0)

- `./run tasks.json answers.json` from the repo root (a shell script wrapping `uv run python -m workbench.runner`). Named in the README.
- Resolves `files/…` relative to the task file's directory.
- **Always writes a valid file:** validate every record with pydantic, write atomically (`tmp` + rename) after every finished task, and checkpoint so a crash resumes.
- **Deadline watchdog:** at `RUN_DEADLINE_MIN` (default 38) unfinished tasks get the best available
  answer (the Q&A fast path), or `refused: true`. Every task id appears exactly once.
- Concurrency `RUN_WORKERS` (default 4), sized to the provider's RPM. Questions first (cheap), documents/briefs in parallel.
- Writes `answers.trace.jsonl` (per-task trace) and `run_report.md` (timings, LLM calls, tokens, refusals, provider used).
- Temperature 0 and fixed seeds where the provider supports them. Models and versions are logged.

**Acceptance:**
- [ ] `samples.json` → valid `answers.json` (checked by `scripts/validate_answers.py` against §4.2) with every id once.
- [ ] Killing the process mid-run and re-running finishes without redoing completed tasks.
- [ ] 60-task synthetic file (40 Q, 10 docs, 10 briefs) finishes in ≤ 30 min on the demo laptop, on the chosen provider.
- [ ] With no network or no API key: still a valid file (all refused or fallback). Never a crash and no file.

### FR-9 UI and proof (P0)

- A web app in the front-end repo (https://github.com/Mcoulyin-Org/qanun-frontend), talking to this repo's FastAPI API (`src/workbench/api/`). Three tabs: **Ask**, **Check a document** (upload), **Draft from a brief**. FR/AR toggle with full RTL.
- Every citation chip `(texte, art.)` → side panel: the passage text (highlighted), its metadata, the FR↔AR twin article, and **"Open the gazette page"**: our local copy in an embedded PDF viewer at `page_start`, plus the `joradp.dz` URL with `#page=N`.
- Agent tabs stream the **trace** as a step list (plan, searches, findings, verification), so the jury sees it "act, not only reply".
- `/passages/{id}` is a permalink, which answers "the jury may ask the team to open any passages ID".
- The UI calls the same agent functions as the run command, through the API: its task endpoints call `agent.solve` (steps streamed with `on_step`) and the API serves the passages and the gazette PDFs. No legal logic in the front-end.
- The API allows the front-end's origin (CORS, one setting) so both run side by side on the demo laptop.

**Acceptance:**
- [ ] From any answer, a claim's gazette page is reachable in **1 click** (chip → panel with the PDF already at the page).
- [ ] Typing any passage ID from `answers.json` in the search box opens it.
- [ ] Arabic answers render RTL and correctly on the demo laptop's browser.

### FR-10 AI gateway (P1, +10 bonus)

- One setting: `LLM_MODEL=<provider>/<model>`, e.g. `gemini/gemini-3.5-flash-lite`, `groq/openai/gpt-oss-120b`, `openrouter/<id>`, `ollama/qwen3:8b`. It overrides the chain for **all** calls (rewrite, agent, verifier). When unset, the existing multi-provider chain applies.
- New `ollama` provider in `llm/providers.py` (`OLLAMA_BASE_URL`, default `http://localhost:11434/v1`). No quota file.
- Embedder/reranker stay local (ONNX). They aren't "the model" the jury would swap.
- README shows both commands: `LLM_MODEL=gemini/… ./run …` and `LLM_MODEL=ollama/… ./run …`.

**Acceptance:**
- [ ] Same 10-question subset runs end-to-end with a hosted model and with an Ollama model, by changing only `LLM_MODEL`.
- [ ] The run report names the provider and model that served each call.
- [ ] A model that can't do JSON mode or tools still works (we parse plain-text JSON, no provider-specific tool calling).

---

## 4. Data contracts

### 4.1 Passage schema (shared contract, **frozen Thu 21:30**)

One passage = one article (or one part of a long article, or the preamble) of one text in one issue
of one edition. Stored as `data/passages/{F|A}{YYYY}{NNN}.jsonl` and as the Qdrant payload.
Pydantic model in `src/workbench/legal/models.py`; changing it needs a PR approved by all four people.

| Field | Type | Example | Notes |
|---|---|---|---|
| `passage_id` | str | `f2020001.dex-19-379.art5.0` | §4.3. Primary key |
| `text` | str | `Art. 5. — Le pharmacien directeur technique …` | Cleaned, faithful article text incl. its label. LLM context + snippet |
| `embed_text` | str | `Décret exécutif n° 19-379 … > Chapitre 2 > Art. 5\n…` | Header + text, for dense/BM25. Never shown |
| `language` | `"fr"\|"ar"` | `fr` | From the edition, not detected |
| `edition` | `"F"\|"A"` | `F` | |
| `issue_year` | int | `2020` | |
| `issue_number` | int | `1` | |
| `issue_date` | str (ISO date) | `2020-01-05` | Gregorian date from the issue header |
| `text_type` | enum | `decret_executif` | `loi, loi_organique, ordonnance, decret_presidentiel, decret_executif, decret_legislatif, arrete, arrete_interministeriel, decision, avis, rectificatif, autre` |
| `text_number` | str \| null | `19-379` | ASCII digits, `YY-NNN` order (§7) |
| `text_date` | str \| null | `2019-12-31` | Signature date (Gregorian) |
| `text_key` | str | `dex-19-379` | Same in FR and AR. Unnumbered: `{type}-{YYYYMMDD}-{n}` |
| `text_title` | str | `Décret exécutif n° 19-379 du … fixant les modalités de contrôle …` | Full heading in this edition's language |
| `citation_text` | str | `Décret exécutif n° 19-379` | Exactly what goes into `citations[].text` |
| `article` | str \| null | `5` | `"1"` for 1er/الأولى, `"5 bis"`, null for preamble |
| `article_label` | str | `Art. 5` | As printed (`المادة 5`) |
| `part` / `part_count` | int / int | `0` / `1` | Split of an over-long article |
| `section_path` | list[str] | `["Chapitre 2 — Contrôle en matière de production …"]` | Titre/Chapitre/Section inside the text |
| `page_start` / `page_end` | int / int | `8` / `8` | **PDF page index, 1-based** (= printed page in the issues checked so far) |
| `pdf_file` | str | `F2020001.pdf` | Local file under `data/pdf/{year}/` |
| `source_url` | str | `https://www.joradp.dz/FTP/JO-FRANCAIS/2020/F2020001.pdf#page=8` | The one-click proof |
| `pdf_sha256` | str | `ab12…` | Ties the passage to the exact file |
| `amends` | list[str] | `["loi-90-11"]` | text_keys this text modifies (best effort, P1) |
| `twin_id` | str \| null | `a2020001.dex-19-379.art5.0` | Same article in the other edition, if found |
| `extraction` | `"text"\|"ocr"` | `text` | |
| `token_count` | int | `212` | Granite tokens (as the existing chunker) |
| `chunker_version` | int | `1` | Bump = rebuild |

Qdrant: point id = `uuid5(NAMESPACE, passage_id)`. Keyword indexes on `language`, `text_type`, `text_key`, `article`, `issue_year`.

### 4.2 Task and answer files

Exactly as in §1.2. Our internal pydantic models:

```python
class Task(BaseModel):  # exactly one of question / document / brief
    id: str
    question: str | None = None
    document: str | None = None  # path relative to the task file
    brief: str | None = None
    instruction: str | None = None


class Citation(BaseModel):
    text: str  # "Décret exécutif n° 19-379"
    article: str  # "5"


class AnswerRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")  # no extra keys in the output
    id: str
    answer: str
    refused: bool
    citations: list[Citation]  # [] when refused
    passages: list[str]  # passage_ids, [] when refused
```

Runner rules: one record per input id, in input order. Unknown task shape → refused record, never a crash. Output is UTF-8 with `ensure_ascii=False`.

### 4.3 Passage ID format

```
{edition}{year}{issue}.{text_key}.{article_key}.{part}
  edition     f | a                          (lowercase)
  year        4 digits
  issue       3 digits, zero-padded          → "f2020001" is the PDF stem, lowercased
  text_key    {type_code}-{number}           e.g. loi-23-12, ord-21-09, dp-20-442, dex-19-379
              unnumbered: {type_code}-{YYYYMMDD}-{n}   n = order in the issue
  article_key art{N}[bis|ter|…] | pre | annex{N} | body
  part        0-based int
regex: ^[fa]\d{7}\.[a-z]+-[0-9a-z-]+(~\d+)?\.(art\d+[a-z]*|pre|annex\d+|body)\.\d+$
```

Type codes: `loi, lo, ord, dp, dex, dl, arr, arri, dec, avis, rect, autre`.
Properties: readable, stable across rebuilds (no hashes, no page numbers), points straight at the
PDF file, and FR/AR twins differ only in the first letter. If the same `text_key` appears twice
in an issue (a rectificatif, say), append `~2` to the text_key of the second occurrence.

---

## 5. Architecture

```mermaid
flowchart LR
    subgraph build["Offline build (make corpus)"]
        S["jo_scrape.py<br/>joradp.dz FR + AR<br/>2020-01 → 2026-11"] --> M[("data/pdf + manifest.jsonl")]
        M --> P["parse<br/>xberg, OCR fallback"]
        P --> C["clean AR<br/>NFKC, bidi, tatweel,<br/>digits, number order"]
        C --> L["legal_chunk<br/>texts → articles → parts<br/>sommaire cross-check"]
        L --> J[("data/passages/*.jsonl")]
        J --> I["jo_index.py<br/>bge-m3 dense + BM25"]
        I --> Q[("Qdrant<br/>payload = passage")]
        L --> R["verify/report.md<br/>build_report.md"]
    end

    subgraph online["Online (UI or ./run)"]
        T["task: question / document / brief"] --> A{"agent router"}
        A -->|question| QA["Q&A loop<br/>rewrite → retrieve → answer"]
        A -->|document| CK["check loop<br/>read → plan → check → fix"]
        A -->|brief| DR["draft loop<br/>plan → retrieve → write → self-check"]
        QA & CK & DR --> RT["retrieve tool<br/>hybrid + RRF + rerank<br/>filters, article expand"]
        RT --> Q
        QA & CK & DR --> GW["AI gateway<br/>LLM_MODEL = provider/model<br/>Gemini · Groq · OpenRouter · Ollama"]
        QA & CK & DR --> V["verifier<br/>claim ↔ passage support"]
        V --> F["render<br/>citations from metadata"]
        F --> OUT["answers.json + trace"]
        F --> UI["Web UI (front-end repo)<br/>via the API<br/>chip → passage → PDF page"]
    end
    M -. "PDF at page_start" .-> UI
```

Design rules:
- **Naming is one setting:** the product name appears only through `APP_NAME` (UI title, API title, run report, README header). Code, imports, env vars, Docker services and passage IDs never contain it, so choosing or changing the name breaks nothing.
- **One core, two front-ends:** `agent.solve(task) -> (AnswerRecord, Trace)` is used by both the runner and the UI. (2026-12-11: optional keyword `on_step`, an async callback the UI uses to stream each `TraceStep` live. The runner doesn't pass it and nothing else changes.)
- **Citations from metadata only:** the LLM picks `[S#]` labels and the app maps them to `citation_text`/`article`/`passage_id`. Hallucinated article numbers become impossible.
- **Local retrieval, hosted or local generation:** retrieval quality doesn't change when the jury swaps the model.

---

## 6. Evaluation plan

### 6.1 Our test set (`eval/legal/`)

| Set | Size | FR / AR | Content |
|---|---|---|---|
| Questions | **120** | 60 / 60 | 30 article lookups ("que prévoit l'art. X de …"), 25 numeric (deadlines, amounts, durations, ages), 20 "which text governs X", 10 amendment / latest-version, 15 cross-lingual (answer only in the other edition's wording), **20 unanswerable** (pre-2020-only law, foreign law, off-topic, future) |
| Documents | **8** | 4 / 4 | Fictional contracts/policies (employment contract, internal rules, lease, commercial agreement…), each with 3–5 **planted defects** labelled with their article |
| Briefs | **8** | 4 / 4 | "Rédige un contrat de travail CDD pour…", "اكتب نظاما داخليا لمؤسسة…" with expected obligations + articles |

Labels per question, same idea as the existing eval (labels name texts and evidence, not chunk ids, so they survive rechunking):
`{id, lang, question, expect: answer|refuse, text_key, article, evidence: [verbatim, folded], gold: [strings], slices}`.
Written by **reading the gazette** (each label carries its `pdf_file` + page). Split 80/20 dev/test by id hash. Test is only looked at for the final numbers.
Mirror the `samples.json` question styles as soon as we get it at kickoff.

### 6.2 Metrics

| Metric | How | Maps to |
|---|---|---|
| Passage hit@5 / MRR@10 | `eval/metrics.is_hit` with `text_key` (+ article) instead of doc topic | retrieval quality |
| Answer correctness | All `gold` strings present (folded); LLM-judge spot check on 30 | 45 pts |
| Citation exact match | `(text_key, article)` ∈ predicted citations | 15 pts |
| Citation precision / recall | Gao et al. 2023 style: NLI-judge whether each cited passage supports its sentence | trust, approach note |
| Refusal accuracy | refuse rate on unanswerable, false-refusal rate on answerable | 45 pts |
| Findings P / R / article-correct | Match predicted findings to planted defects (judge + manual check) | 40 pts |
| Draft obligations covered | Expected obligations present + sourced | 40 pts |
| Schema validity, wall time, LLM calls per task | Runner report | "parse or zero", 45 min |
| Collection | Issues/year, FR–AR parity, sommaire match rate | 20 pts |

### 6.3 How we run it

- `uv run python -m eval.legal.run_retrieval --label X`: builds on the existing `eval/run_eval.py` (in-memory or local Qdrant, no LLM, a few minutes).
- `./run eval/legal/tasks_dev.json out/dev_answers.json` then `uv run python -m eval.legal.score out/dev_answers.json`: the **same run command** the jury uses, scored against our labels. Uses `RecordingGenerator` record/replay so re-scores cost no quota.
- Results go to `eval/results/legal/<UTC>-<label>.md`. The approach note quotes the latest dev + final test numbers and what changed between runs.
- Cadence: retrieval eval after every chunker change, full dev run every ~4 h from Fri morning, test run Sat ~07:00 and after freeze.

---

## 7. Risks and mitigations

| Risk | What we saw / why | Mitigation |
|---|---|---|
| **Arabic extraction quality** | Checked on `A2020001.pdf` with pdftotext: there *is* a text layer, but (1) **presentation-form glyphs** (`اﳉريدة`, `ﰲ`) → fixed by NFKC; (2) **bidi control marks** everywhere; (3) justified text leaves **spaced tatweel** (`اﳌـ ـ ـوافق`); (4) Arabic-Indic and ASCII digits mixed (`2٠١١`); (5) **text numbers in reverse order** (`٣٧٩–١١` for 11-379); (6) **two columns interleaved** in reading order. xberg's output is unknown yet. | Hour 1: compare xberg vs pdftotext `-layout` vs PyMuPDF blocks on 3 AR issues and pick per-column extraction. Cleanup pass (§2.2). Number fix: `YY-NNN` must have `YY` ∈ 19–26, else swap; cross-check against the FR twin at the same sommaire position. Fallback: OCR (Tesseract ara) on pages that fail a quality check (share of Arabic letters, article regex hit rate). Last resort: answer AR questions from FR passages via the twin link, in Arabic. |
| **Embedding time on CPU** | The existing pipeline measured ~6.3 chunks/s on 4 threads. Rough estimate: ~500–600 issues per edition × ~30 pages → ~35k pages, ~100k+ passages → **~4–5 h on one laptop**. *(Estimate, to replace with the real count Thu night.)* | Start indexing in priority order (lois, ordonnances, décrets présidentiels/exécutifs first; individual decisions last). Shard by year across **all 4 laptops** overnight (N processes × fewer threads each), then merge JSONL + vectors into one collection. BM25 needs no embedding, so it indexes everything immediately as a fallback. Index once and keep the vectors in `data/vectors/*.npy` so a re-index doesn't re-embed. Skip pure nomination/individual decrees if time runs out (logged in the report). |
| **LLM rate limits in the 45 min** | Free tiers: Gemini 15 RPM, Groq 8k TPM. A document task is ~10–15 calls. | Pay for one hosted tier for the run (cost goes in the README). Keep the existing multi-key pools + 429 handling as fallback. `RUN_WORKERS` sized to RPM. Bounded calls per task. Watchdog at 38 min. **Rehearse the full run twice** on a 60-task file with the exact key setup. |
| **Unparseable `answers.json`** | Scores zero. | Pydantic `extra="forbid"` + atomic write after each task + final validator + every id once, even on crash (top-level try/finally writes refusals). Also run `scripts/validate_answers.py` by hand before sending. Keep the last good file. |
| Wrong text boundaries / article numbers | Citations score depends on it | Sommaire cross-check, golden tests on 5 issues, report of anomalies (article numbers going backwards, duplicates). |
| Amended articles answered with the old wording | Judged against the JO "as published up to 30 Nov 2026" | `amends` metadata, retrieval pulls the amending text, the prompt says to prefer the latest. Test slice of 10. |
| Questions about codes from before 2020 (only their amendments are in scope) | The base text is not in our collection | Answer from the 2020+ amending text if it states the rule, else refuse (FR-5.2). Explain this in the approach note. |
| Reproducibility re-run by the jury | They need our index, which takes hours to rebuild | Prebuilt index as a GitHub Release (same format as h4.1) + `make fetch-index` (Q4 answered: preferred by the jury). `make corpus` stays for a full rebuild. Temperature 0, log the models. |
| Reranker truncates long articles (512 tokens) | mmarco limit | Articles split into parts at ~400 tokens. Article expansion happens after reranking. |
| joradp.dz slow or blocking scrapers during the event | Shared site, 100+ teams | Start downloading at kickoff, throttle, resume. Share nothing outside the team (PDFs aren't pushed). |
| Licensing of the reused code | The imported code had no LICENSE | Everyone who wrote it must agree to Apache-2.0 before the repo goes public (Q1). |
| Team stays up 40 h | Quality drops at 4 am | Two sleep shifts (§9). Feature freeze Sat 08:00, no exceptions. |

---

## 8. Work split (4 people)

| Person | Owns | First deliverable | Files |
|---|---|---|---|
| **P1 Corpus** (`nisbenz`) | Scraper, extraction + AR cleanup, legal chunker, metadata, FR↔AR links, indexing, collection report | Passage schema (with everyone) + 20 issues of passages by Thu 23:30 | `scripts/jo_*.py`, `ingest/legal_chunk.py`, `legal/models.py`, `text/normalize.py` |
| **P2 Agent** (`rmz-24`) | Q&A loop, prompts, citation rendering, refusal, verifier, check + draft agents, traces | Q&A on the 20-issue fixture by Fri 04:00 | `agent/`, `llm/prompts.py`, `answer.py` |
| **P3 Run / eval / gateway** (`abdelrzz9`) | Runner + validator + watchdog, eval set tooling and scoring, AI gateway + Ollama, rate-limit config, run rehearsals | Always-valid `./run` (all refused) by Thu 23:00 | `runner/`, `eval/legal/`, `llm/providers.py`, `run` |
| **P4 UI / docs / pitch** (`AnisCHD`) | Web UI (Ask, Check, Draft, passage panel, PDF viewer, RTL), fictional test documents + briefs, README, approach note, costs, demo, pitch | UI shell on mock answers by Fri 06:00 | The front-end repo, `api/`, `README.md`, `LICENSE`, `eval/legal/files/` |

Everyone writes test questions (≥ 30 each, 15 FR + 15 AR). P4 writes the planted-defect documents.

### 8.1 Rebalance (P2 carries 100 of the 210 pts)

P2's slice (Q&A + check + draft) is the heaviest, and P1 and P4 have slack after their first
milestones. Two planned moves:

| When | Who | Moves to | Scope | P2 keeps |
|---|---|---|---|---|
| **Fri 14:00** (after H4 + full index) | **P1** | **Arabic quality** | The AR slice of the eval: find and fix AR retrieval misses, the AR `citation_text` forms (`المرسوم التنفيذي رقم …`), FR↔AR `twin_id` linking, the AR number-order fixes. Owns the "French and Arabic" line (15 pts) | The prompts. P1 sends prompt changes as PRs P2 reviews |
| **Fri 14:00** (UI shell done Fri 06:00, wiring waits on H6) | **P4** | **Co-owns FR-7 drafting** | Draft templates per document type (section skeletons for the common contract/policy types), the brief → parameters extraction prompt, placeholder rules, and the "usable output" human rating of the 8 test drafts | The draft loop itself (retrieve → write → self-check) and the shared verifier |

Rules:
- P2 stays the single owner of `agent.solve` and the verifier. Helpers work in their own files (`agent/draft_templates/`, `eval/legal/ar_*`) and send PRs that P2 reviews.
- P4's UI wiring (Fri 18:00) still comes first. Drafting help fills the gaps before and after it.
- If dry run #1 (Fri 20:00) shows checking is the weakest flow, P4 moves from drafting to the check agent's test documents and findings scoring. P3 makes that call from the numbers.
- 2026-12-11: P3 (`abdelrzz9`), who finished their slice, helps P4 with the UI, in the front-end repo only. P4 keeps the desktop French flows, the 1-click gazette page and the real API wiring. P3 takes the Arabic desktop screens, the RTL polish and the Arabic copy. History and mobile layouts are stretch goals, after the rest (mobile stays out of scope per §10). Drafting, test documents, README and pitch stay with P4.

**Handoff points:**

| # | When | From → To | What |
|---|---|---|---|
| H1 | Thu 21:30 | all | `legal/models.py` (Passage, Task, AnswerRecord, Trace) merged. **Frozen** |
| H2 | Thu 23:30 | P1 → P2, P3, P4 | `fixtures/passages_20.jsonl` + a local index built from it |
| H3 | Fri 04:00 | P2 → P3, P4 | `agent.solve(task) -> (AnswerRecord, Trace)` signature + Q&A working on the fixture |
| H4 | Fri 10:00 | P1 → all | **Corpus indexed** checkpoint (priority texts, both editions) |
| H5 | Fri 14:00 | P3 → all | `LLM_MODEL` gateway merged. All code goes through it |
| H6 | Fri 16:00 | P2 → P4 | Check + draft traces stable enough for the UI |
| H7 | Sat 08:00 | all → P3 | Feature freeze. Only bug fixes P3 approves |

Branches: `p1/…`, `p2/…` → `main` via small PRs. `make check` green before merge (same CI checks as before).

---

## 9. Timeline (Thu 20:00 → Sat 12:00)

| Time | Milestone | Owner |
|---|---|---|
| **Thu 20:00** | Kickoff. Read `samples.json`. Ask the organizers the Open Questions | all |
| Thu 20:30 | Repo: import the back-end as `workbench`, add LICENSE, strip old data, CI green | P3 |
| Thu 20:30 | **Scraper running** (full download in background) | P1 |
| Thu 21:30 | **H1: schemas frozen** | all |
| Thu 23:00 | `./run` writes a valid all-refused `answers.json` for `samples.json` | P3 |
| Thu 23:30 | **H2:** 20-issue passages + AR extraction choice made | P1 |
| Fri 01:00 | Full download done, collection report v1. Full parse + chunk running | P1 |
| Fri 02:00 | Embedding sharded over the laptops (overnight) | P1 + all laptops |
| Fri 02:00–08:00 | Sleep shift A (P1, P4) / shift B (P2, P3) swap at 05:00 | all |
| Fri 04:00 | **H3:** Q&A end-to-end on the fixture | P2 |
| Fri 06:00 | UI shell + passage panel on mock data | P4 |
| **Fri 10:00** | **H4: corpus indexed** (priority texts FR + AR). First dev eval on the real index | P1, P3 |
| Fri 12:00 | Test set v1 (120 Q labelled, 8 docs, 8 briefs) | all, P3 merges |
| Fri 14:00 | **H5: gateway** (hosted + Ollama) | P3 |
| Fri 14:00 | Full corpus indexed (everything) | P1 |
| Fri 14:00 | **Rebalance (§8.1):** P1 → Arabic quality, P4 → co-owns drafting | P1, P4 |
| Fri 16:00 | **H6:** check + draft agents v1 with traces | P2 |
| Fri 18:00 | UI wired to the real agents | P4 |
| **Fri 20:00** | **Dry run #1:** 60-task file, timed, scored | P3 |
| Fri 20:00 | P3 decides whether P4 stays on drafting or moves to checking (§8.1) | P3 |
| Fri 20:00–Sat 04:00 | Fix by eval numbers (biggest losses first). Sleep shifts again | all |
| Sat 04:00 | **Dry run #2** with the exact run-day keys and laptop | P3 |
| **Sat 08:00** | **Feature freeze** | all |
| Sat 08:00–10:00 | Test-set numbers, README (models, costs, run command, gateway), approach note | P3, P4 |
| Sat 08:00–09:00 | Final index release cut and uploaded (same format as h4.1) | P1 |
| Sat 10:00 | Demo rehearsal (FR + AR, each flow, open a passage ID live) and a timed 5-min pitch run-through | P4 + all |
| Sat 10:30 | Final push with the judge `.env` (Q12), both repos public, tag `v1.0`. Fresh-clone check of `make models && make fetch-index && ./run samples.json` + `validate_answers.py`, done by 11:15 | P3 |
| Sat 11:15 | PDF and demo video public | P4 |
| Sat 11:30 | The team lead submits the form once every link (repos, release, PDF, video) opens from a logged-out browser. One submission, no resubmit | team lead |
| **Sat 12:00** | **Coding stops.** Task file arrives → run → validate → send within 45 min | P3 (runs), P2 (watches traces) |
| After judging | Revoke the judge key (Q12) | P3 |

---

## 10. Out of scope

- Issues before 2020-01-01 or after 2026-11-30. Consolidated texts. Any source other than joradp.dz (incl. Wikipedia, legal databases, court decisions).
- Legal advice beyond what the texts say: no case law, no doctrine, no "your chances in court".
- English as an answer language (the brief asks for FR + AR; we keep the EN rewrite only for retrieval).
- Darija/arabizi tuning (the existing rewrite handles it; we don't measure it).
- User accounts, multi-tenancy, document storage, upload admin, deployment to a server.
- Fine-tuning any model.
- Real personal data in demos or test documents.
- Mobile app, PDF export of drafts (P2 at best).

---

## 11. Open questions for the organizers

| # | Question | Why it matters | Our default if no answer |
|---|---|---|---|
| Q1 | May we build on pre-existing code that team members wrote before the event? | Fairness rules | Disclose it in the README. All its authors relicense under Apache-2.0 |
| Q2 | Are the "Final deliverables" (30 pts) known? Slides, video, deployed URL? | 30 pts with no spec | **Answered 2026-12-11:** PDF (fixed outline) + demo video + 8-min pitch, all public, due Sat 12:00 (§1.1 rubric) |
| Q3 | Exact format of `citations[].text` and `.article` in the key (`"Loi n° 23-12"` vs `"loi 23-12"`, `"5"` vs `"Art. 5"`)? Matched exactly or normalized? In the task's language, or either? | 15 pts | `"Décret exécutif n° 19-379"` / `"5"`, in the task's language |
| Q4 | May we publish a prebuilt index/vector snapshot (not PDFs) for the reproducibility re-run? | Rebuild takes hours | **Answered 2026-12-11:** preferably yes, with setup steps. A GitHub Release like h4.2 (`passages_full.tar.gz` + `vectors_baai_bge-m3_full.tar` + `SHA256SUMS`, no PDFs) + `make fetch-index` (`jo_index.py --from-cache --recreate`, ~9 min, no GPU; also supports `INDEX_URL` for a `data/qdrant` tarball) (FR-1) |
| Q5 | Is the passage ID format free? Must an ID resolve to something the jury can open without our app? | Source checks | Our format + `/passages/{id}` in the UI |
| Q6 | Roughly how many tasks are in the final file, and what's the mix (questions / documents / briefs)? | Sizing workers and the 45-min budget | Plan for ~60 |
| Q7 | Do "consolidated texts" include the 2020 Constitution as published in the JO? And are annexes/tables in scope? | Corpus boundaries | Include anything published in an issue of the window, as published |
| Q8 | Supplements and special issues (e.g. finance law annexes, "numéros spéciaux"): part of "the issues"? | Completeness score | Include any PDF in the FTP year folders dated in the window |
| Q9 | Does the jury's "model we did not choose" re-run use our keys or theirs? Hosted or local? | Gateway design | Any OpenAI-compatible endpoint via `LLM_MODEL` + `*_API_KEY` / `OLLAMA_BASE_URL` |
| Q10 | Is a paid API tier allowed (just declared with its cost)? | Rate limits in the 45 min | Yes, declared in the README |
| Q11 | Should a task that asks about pre-2020 law (only partly amended since) be refused or answered from the amendment? | Refusal policy | **Answered 2026-12-11:** only the window counts. Answer from the in-window text if it states the rule, else refuse. Never use the pre-2020 original |
| Q12 | The announcement says to push our env file. Does that mean working API keys, or the settings without secrets? | Public repo = leaked keys within minutes | **Answered 2026-12-11:** "include what the judge needs to run the solution". Decision: the final push commits a `.env` holding the run settings (`LLM_MODEL`, `OPENAI_BASE_URL`, `QDRANT_URL`, `RUN_*`) and **one dedicated judge key**: new, used for nothing else, with a hard spending cap, revoked after judging. P3 writes it from scratch in the 10:30 fresh clone and adds it with `git add -f .env`. Never a teammate's local `.env` (it holds every team key and the `make env` secrets), never committed before 10:30 (git history keeps it). Before 10:30, check GitHub push protection accepts the key's format and the provider doesn't auto-revoke it when it's found in a public repo |

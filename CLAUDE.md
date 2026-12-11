# CLAUDE.md

Guidance for Claude Code (and humans) working in this repo during the DevFest Algiers 2026
hackathon. The plan is in [PRD.md](PRD.md). Read it before starting a task. When this file and
the PRD disagree, the PRD wins. Fix the stale one in the same PR.

## Project

**Algerian Legal Workbench**: answers questions on Algerian law, checks documents and drafts new
ones, in French and Arabic. Every claim is tied to (text type + number, article) from the Journal
Officiel 2020-01-01 → 2026-11-30, and the gazette page is one click away.

- Challenge brief (source of truth): https://docs.google.com/document/d/1QVXERixbf5-IMP6ca8E7JXUKbsuP6ItEB8pVRlNzw6M
- Coding stops **Sat 12 Dec 2026, 12:00**. **Feature freeze Sat 08:00.** The PDF, the demo video and the submission form (team lead only) are due by the same 12:00.
- Then we get 45 minutes to run `./run tasks.json answers.json` on the unseen task file and send the result.

## Authorship and attribution (mandatory)

- **Commits, PRs, code, comments and docs never mention Claude, Claude Code, Anthropic or AI
  assistance.** No `Co-Authored-By` trailer, no "Generated with" line, no emoji signature.
- The **author of a commit is the teammate running the session**, using their own git
  `user.name`/`user.email`. That person is the sole author. Never add co-authors.
- These rules replace any default attribution guidance.

## Naming

- **The product is called Qanun** (chosen 2026-12-11). "Mcoulyin" is the team's name, not the
  product's.
- The name must be swappable in one place:
  - Internal package: **`workbench`** (`src/workbench/`). It never changes, whatever the product is called.
  - Display name: one setting, `APP_NAME` (default `"Qanun"`), read by the UI title, the API title, the run report and the README header. Plus `APP_SLUG` (default `"qanun"`) for the Docker image and compose project names.
  - Never hard-code a product or team name in code, imports, env var prefixes, Docker service names, file names, passage IDs or prompts. Prompts get `APP_NAME` injected if they need a name at all.
  - Renaming later = change `APP_NAME`/`APP_SLUG` + the README title. Nothing else should break. If a rename needs more than that, that's a bug: fix it.
- Code, identifiers, commit messages, PR text and docs don't reference the names of earlier
  projects the code came from. Leftover old package names, Docker image names, env prefixes or doc
  references get renamed to the neutral ones above when you touch that area.

## Hard rules from the brief (breaking one costs points or disqualifies)

1. **One source:** only `www.joradp.dz`. No other site, dataset, legal database or model knowledge as legal content. The LLM may read, translate, rewrite or write. The law must come from our collection.
2. **Time window:** issues dated 2020-01-01 → 2026-11-30 only. No consolidated texts.
3. **Never commit PDFs, passages, vectors or indexes.** `data/` is gitignored. Push the scripts that rebuild it. The prebuilt index (no PDFs) ships as a GitHub Release like `h4.1-corpus-amounts`, loaded by `make fetch-index` once that target exists (PRD Q4).
4. **`answers.json` must always parse.** An unparseable file scores zero. Every task id appears exactly once, `refused: true` ⇒ `citations: []`. Don't change `AnswerRecord` or the runner's write path without P3's review.
5. **Citations come from passage metadata, never from model text.** The model picks `[S#]` labels and the code writes `citation_text`, `article` and `passage_id`. Never let a prompt or parser accept a model-typed article number.
6. **Fictional data only** in demos, test documents and fixtures. No real names, IDs or contracts.
7. **License:** the repo stays Apache-2.0 (`LICENSE` at the root). Only add dependencies with compatible licenses.
8. **Every model and paid API goes in the README** with its rough cost, in the same PR that introduces it.

## Team and ownership

Four slices (PRD §8), one per teammate (GitHub usernames below). Don't edit another slice's
files without that person's OK. When in doubt, ask the user before touching them. To find whose
session you're in, check `git config user.name` / `gh api user --jq .login`. Your own slice is
the one to work in by default.

| Slice | Owns |
|---|---|
| **P1 Corpus** (`nisbenz`) | `scripts/jo_*.py`, `src/workbench/ingest/legal_chunk.py`, `src/workbench/text/normalize.py`, collection report. From Fri 14:00: Arabic quality |
| **P2 Agent** (`rmz-24`) | `src/workbench/agent/`, `src/workbench/llm/prompts.py`, `src/workbench/answer.py`, the verifier. Sole owner of `agent.solve` |
| **P3 Run / eval / gateway** (`abdelrzz9`) | `run`, `src/workbench/runner/`, `eval/legal/`, `src/workbench/llm/providers.py`, `scripts/validate_answers.py`. Approves changes after the freeze |
| **P4 UI / docs / pitch** (`AnisCHD`) | The front-end repo (https://github.com/Mcoulyin-Org/qanun-frontend), `src/workbench/api/`, `README.md`, `LICENSE`, `eval/legal/files/`. From Fri 14:00: co-owns drafting (`src/workbench/agent/draft_templates/`) |

### Frozen contracts (changing one needs all four to approve the PR)

- `src/workbench/legal/models.py`: `Passage`, `Task`, `Citation`, `AnswerRecord`, `Trace` (PRD §4).
- Passage ID format: `{f|a}{YYYY}{NNN}.{text_key}.{article_key}.{part}`, e.g. `f2020001.dex-19-379.art5.0` (PRD §4.3).
- `agent.solve(task) -> (AnswerRecord, Trace)`: the one entry point for both the runner and the UI.
- `LLM_MODEL=<provider>/<model>`: every LLM call goes through the gateway. No direct SDK calls elsewhere.

## Git workflow

- `main` must always run `./run` on `samples.json` and produce a valid file. Never break it.
- Branch per task: `p1/arabic-cleanup`, `p2/check-agent`, … Small PRs (< ~400 lines) and merge often. Long-lived branches cause conflicts at 3 am.
- `git pull --rebase` before starting and before pushing. **Never force-push `main`.** Never rewrite pushed history on shared branches.
- Commit messages: one lowercase imperative line, no prefix, no trailing period, e.g. `split gazette issues by article`. Add a body only for a non-obvious why.
- Stage specific paths. Never `git add -A` or `git add .` (data, `.env` and PDFs live next to code).
- Run `make check` (lint + fast tests) before every commit. Don't merge red CI.
- Only commit or push when the teammate running the session asks.
- After the freeze (Sat 08:00): bug fixes only, each approved by P3.

## Commands

Planned in the PRD. Mark a row as built when its target exists.

```bash
uv sync --locked                      # install
make check                            # uv lock --check, ruff check + format check, fast pytest
make corpus                           # scrape → parse → chunk → index (hours, resumable)
make fetch-index                      # planned (P3): download + load the prebuilt index release
./run tasks.json answers.json         # THE run command (named in the README)
uv run python scripts/validate_answers.py answers.json
uv run python -m eval.legal.run_retrieval --label <name>
./run eval/legal/tasks_dev.json out/dev.json && uv run python -m eval.legal.score out/dev.json
make dev                              # API on http://localhost:8000 (the UI is in the front-end repo)
```

## Code conventions

- Python 3.12, uv (`pyproject.toml` + `uv.lock`), ruff (line length 100, rules `E,F,W,I,B,UP`), pytest, structlog. Plain Python, no agent framework.
- Pure, deterministic functions for text processing and chunking. Test them with golden fixtures from real (public) gazette pages.
- Keep every LLM call explicit and bounded. No hidden retries. Each agent has a max-calls budget.
- Settings via pydantic-settings, each with a default and a one-line reason. Add to `.env.example` only what a teammate must set.
- Arabic text: NFKC, bidi marks stripped, tatweel removed, digits as ASCII in metadata. Stored passage text stays faithful otherwise.
- Never log document text, user documents or API keys.

## Shared resources (don't burn them)

- **API keys** live in `.env` only, never in code, logs, commits or chat. Rotate one immediately if it leaks. `.env` stays gitignored. The one exception is the judge `.env` P3 commits in the Sat 10:30 final push: run settings plus one dedicated, capped key, revoked after judging (PRD Q12). Never commit your own `.env`.
- LLM quota is shared by the team. Use the eval's record/replay mode for re-scoring, and don't run loops over the full test set without telling the team.
- **joradp.dz:** ≤ 4 concurrent requests, resumable downloads. Download once, then share the PDFs over the local network, never via the repo.
- The index takes hours to build. Never delete or reindex the shared collection without telling P1.

## Eval discipline

- The test split (`eval/legal/*_test*`) is not used for tuning. Only P3 runs it, at the planned times (Sat ~07:00 and after the freeze).
- Every change that claims a gain shows a before/after number from the dev split in the PR description.
- Keep result summaries in `eval/results/legal/`. The README approach note quotes them.

## Working rhythm

- Check [PRD.md](PRD.md) for scope. Anything not in it needs a quick team OK, and it's probably out of scope.
- Timebox: stuck > 30 min → ask a teammate. A broken approach after 1 h → fall back to the simpler one.
- Decisions that change a contract, a rule or the plan go into PRD.md in the same PR (a short dated line is enough).
- Before adding a dependency: check it exists on PyPI, check its license, run `uv lock`, and say why in the PR.
- When you finish a milestone or handoff (PRD §8 H1–H7), post it in the team chat with how to use it.

# Agent traces: what the UI can rely on

`agent.solve(task) -> (AnswerRecord, Trace)` is the only entry point (PRD §4). This note says
what is in the `Trace`, so the UI can show each step and the result without reading the agents.
The models are in `src/workbench/legal/models.py` (frozen). Everything below is in the `detail`
dicts, which are not frozen: P2 keeps this note in step with the code, and the tests in
`tests/test_agent_{qa,check,draft}.py` pin the shapes. `tests/test_agent_trace_contract.py`
pins every check and draft step's exact `detail` keys.

**Stable from H6 (Fri 16:00) to the end:** no key in the tables below is renamed or removed. A
new key may be added; the UI ignores keys it doesn't know. Step titles are for display only:
don't parse them, the counts are in `detail`.

## Where to read what

| You want | Read |
|---|---|
| The answer text, its citations and passage IDs | `AnswerRecord.answer`, `.citations`, `.passages`, as in `answers.json` |
| Refused or not, and why | `AnswerRecord.refused` + `.answer` (the reason, in the task's language) and `Trace.outcome` |
| The steps panel | `Trace.steps`, in order: show `title`, open `detail` on click |
| A structured result (findings table, draft parts) | The **last step, kind `answer`**, of a check or draft task |
| Cost and time | `Trace.llm_calls`, `.prompt_tokens`, `.completion_tokens`, `.duration_ms`, and per step |

- `Trace.language` is the language the answer is written in (`"fr"` / `"ar"`): set `dir="rtl"`
  for `"ar"`.
- `step.passages` lists the passage IDs a step used or produced. A passage ID opens the passage
  panel (PRD §4.3).
- `title` is plain English for the developer view. User-facing text (answers, reasons, findings,
  drafts) is always in the task's language.
- Steps are appended in the order they ran. To stream them live, pass
  `solve(task, on_step=callback)`: `await callback(step)` runs once per step, in order, as soon
  as the agent adds it, the final `answer` step included, and all calls finish before `solve`
  returns. A callback that raises is logged and skipped; one still busy 5 s after the task
  ends is cancelled. It never slows or breaks the task, and the returned trace is the same.
- A scenario tree leaf calls `solve(task, facts=[{question, answer}], passages=[id, …])`. The
  facts reach the prompts as the user's own statements (the Q&A answer and rewrite, the check's
  instruction, the draft's brief: an answered fact is never listed in `missing`) and are never
  cited. The passages are pinned first (see the `search` rows). Without them, nothing changes.

## Outcomes

| `Trace.outcome` | Meaning | `AnswerRecord` |
|---|---|---|
| `answered` | An answer, report or draft with at least one citation | `refused: false` |
| `refused` | Nothing in the collection supports an answer (FR-5) | `refused: true`, `citations: []`, `answer` = reason |
| `fallback` | The LLM was unavailable or not configured | `refused: true`, `answer` = "service unavailable" reason |
| `error` | The agent raised (a bug): the last step is `error` with `detail.error` | `refused: true`, `answer` = generic reason |

A missing or unreadable document (check tasks) is `refused`, and its last step is
`error`: "Document not found: …" or "Document unreadable: …".

## Step kinds

`plan`, `search`, `read`, `check`, `draft`, `verify`, `answer`, `error`. A `detail.error` that
is not `null` means that step's LLM call failed or its reply was unusable, and the agent carried on
without it (the title says "(failed: …)" or "skipped").

## Q&A (`kind: "question"`)

Typical steps: `plan` → `search` → `answer` → `verify`, and again from `search` if a round finds
nothing (at most 3 rounds).

| Step | `detail` |
|---|---|
| `plan` "Rewrite the question for search" | `query`, `translations` (`{"ar": "…"}`), `error` |
| `search` "Search round N[ in dex-19-379 and its amendments][, art. 16 fetched][, N passage(s) from the request pinned][, N passage(s) of the previous answer kept]: …" | `query`, `arms` (`[{text, language}]`), `filter` (text keys), `pinned` (passage IDs of named articles, then of the passages the request sent (a scenario tree leaf's `passages`), then of the articles the previous answer cited), `hits` (`[{id, score}]`) |
| `answer` "Answer citing N article(s)" / "Answer: not found in these passages" | `not_found`, `invalid_labels`, `citations` (`[{text, article}]`), `provider` |
| `verify` "Verify: dropped N of M claim(s)" / "all M claim(s) supported" / "skipped (…), answer kept" | `checked`, `dropped` (sentences removed), `error`, `citations` (after the drop) |

The final answer and citations are the `AnswerRecord`'s (after the verifier), not the `answer`
step's.

## Document check (`kind: "document"`)

Steps: `read` → `plan` (classify) → `search` → [`search` (in the governing text)] → `plan`
(checklist) → `check` (one per batch of requirements) → `verify` → **`answer`**.

| Step | `detail` |
|---|---|
| `read` "Read d01_cdd.txt: 5 clause(s)[ (cut: too long)]" | `file`, `clauses` (`[{id: "C1", title, page}]`), `cut` |
| `plan` "Classify: …" | `doc_type`, `domain`, `queries`, `error` |
| `search` "Search the rules: …" | `queries`, `hits` |
| `search` "Search in loi-23-12: …" | `queries`, `hits`, `filter`: as for drafting (below). Up to 8 more passages from the text most citable passages come from. Absent when the first search found no citable article |
| `search` "Pinned N passage(s) from the request" | `pinned` (the passage IDs the request sent, a scenario tree leaf's `passages`, that are in the index). Put first among the rules; `step.passages` is the merged list. Only when the request sends passages |
| `plan` "Checklist: N requirement(s)" | `requirements` (`[{id, text, kind, passages}]`; `kind` is `content`, a clause the document should hold, or `duty`, an act of a party outside the document), `error` |
| `check` "Check N requirement(s): …" | `findings` (`[{requirement, status, clause, quote, issue, fix}]`, before the verifier; `clause` is the clause id or `null`), `not_judged` (requirement ids), `duties_not_missing` (ids of `duty` requirements the model called missing: dropped, a document can't lack a party's act), `error` |
| `verify` "Verify: dropped N of M finding(s)" | `dropped` (rule texts), `dropped_requirements` (ids), `error`. M counts the issues before they are merged (see below), so it can exceed the report's issue count |
| **`answer`** "Report: N issue(s), M requirement(s) met" | `doc_type`, `cut`, `findings`: see below |

`answer.detail.findings` is the table to show: verified and joined, issues first and then the
requirements met, in the report's order (a real one, from the fictional fixture contract):

```json
{
  "requirement": 1,
  "status": "contradicted",
  "rule": "La durée maximale du contrat à durée déterminée est portée à trente-six (36) mois.",
  "issue": "La durée du contrat excède la limite maximale autorisée de trente-six (36) mois.",
  "fix": "Le présent contrat est conclu pour une durée de trente-six (36) mois.",
  "clause": {"id": "C3", "title": "Article 2 — Durée", "page": null},
  "quote": "Le présent contrat est conclu pour une durée de quarante-huit (48) mois.",
  "citations": [{"text": "Décret exécutif n° 25-9002", "article": "3"}],
  "passages": ["a2025090.dex-25-9002.art3.0", "f2025090.dex-25-9002.art3.0"]
}
```

- `status`: `contradicted` (non-compliant), `missing` (the document lacks it), `satisfied`.
- One clause flagged twice under the same text is **one** finding: it cites the articles of both,
  and its `issue` and `fix` hold both sentences when they differ. Two different texts (a law and
  its decree) can still each flag the same clause.
- Likewise, `missing` findings that cite exactly the same articles are **one** finding (an article
  asking for several provisions), with every `issue` and `fix` sentence kept.
- `clause` is `null` for a missing clause. `page` is `null` for text documents.
- `passages` may hold both editions of an article (FR `f…` and AR `a…`): open the one in
  `Trace.language`.
- `quote` is an exact substring of the document text (checked by the code), or `""`. Use it to
  highlight the clause.
- `issue` and `fix` are `""` when the status is `satisfied`.
- `fix` may hold placeholders in capitals in square brackets: show them as fields to fill in.

## Drafting (`kind: "brief"`)

Steps: `plan` (brief) → `search` → `plan` (scope) → [`search` (in the governing text)] →
`plan` (checklist) → `draft` → `check` (self-check, one per batch of requirements) →
[`draft` (revision)] → `verify` → **`answer`**.

| Step | `detail` |
|---|---|
| `plan` "Plan: …" | `doc_type`, `parties`, `facts`, `missing`, `queries`, `error` |
| `search` "Search the rules: …" | As for the document check. The brief's text is the last query (instead of the instruction) |
| `plan` "Scope: N of M text(s) kept, K passage(s) left out" | `excluded` (`[{text_key, reason}]`: the texts whose title shows they govern other parties, a sector or a kind of act the brief isn't about; their passages are dropped and the governing text is picked from the rest), `error` (the call failed: every text is kept). Absent when the first search found nothing. `step.passages` are the kept ones |
| `search` "Pinned N passage(s) from the request" | As for the document check, after the searches |
| `search` "Search in loi-23-12: …" | `queries`, `hits`, `filter` (the text keys searched: the text most of the first search's citable passages come from). Only new passages, in `step.passages`. Absent when the first search found no citable article |
| `plan` (checklist), `check` | As for the document check. Here `check` is the draft's self-check |
| `draft` "Draft: N chars, M passage(s) cited" | `chars`, `labels`, `error` |
| `draft` "Revise: N problem(s) fixed" / "Revise failed (…): first draft kept" | `problems`, `error` |
| `verify` "Verify: dropped N of M sourced sentence(s)" | `checked`, `dropped`, `error` |
| **`answer`** "Draft ready: …" | See below |

`answer.detail` holds the draft in parts, so the UI doesn't have to parse Markdown:

| Key | What |
|---|---|
| `document` | The draft itself, Markdown, references rendered (`(Loi n° 25-9001, art. 20)`), without the notes and the list of facts to complete |
| `notes` | Brief requests the law forbids and how the draft handled them, one sentence pair each with its reference (`[]` when none). Shown in the answer under "Points d'attention" / "تنبيهات" |
| `missing` | Facts the brief did not give, in the task's language. Shown under "Informations à compléter" / "معلومات يجب استكمالها" |
| `placeholders` | The placeholders in `document`, once each, in order (`["[NOM DU SALARIÉ]", "[DURÉE ≤ 6 MOIS]"]`): candidate form fields |
| `citations` | `[{text, article}]`, same as `AnswerRecord.citations` |
| `doc_type` | The document drafted |

`AnswerRecord.answer` is `document` + the notes + the facts to complete, as one Markdown text.

## Interview (scenario tree, `POST /api/v1/interview/next`)

Not a task: the web UI's scenario tree asks, one question at a time, the facts that change which
rule applies, then runs the leaf with `solve(task, facts=…, passages=…)`. The back-end is
stateless: the UI keeps the tree and sends the root, the path from the root and the passages of
the previous step on every call (`agent/interview.py`, `api/interview.py`).

Request:

```json
{"root": {"kind": "question" | "brief" | "finding", "text": "…", "finding": {…} | null},
 "path": [{"question_id": "q1", "question": "…", "answer": "…", "choice_id": "c1" | null,
           "choices": ["…", "…"]}],
 "passages": ["f2025090.dex-25-9002.art3.0"]}
```

`finding` is required for (and only for) a `finding` root: the finding object of a check report
(`answer.detail.findings[i]` above). `choices` (optional, up to 8 labels) are the labels the
question offered: the prompt then shows a picked answer with the ones it ruled out, so "Autre"
settles the cases it excludes. Limits: `root.text` 4 000 characters, `path` 6 steps, each
question and answer 500 characters, `passages` 40 valid passage IDs. A bad request is a 422.

Response, one of:

```json
{"type": "question",
 "question": {"id": "q2", "text": "…", "choices": [{"id": "c1", "label": "…"}],
              "free_text": true, "why": "… (Loi n° 25-9001, art. 12 bis)",
              "citations": [{"text": "Loi n° 25-9001", "article": "12 bis"}],
              "passages": ["f2025090.loi-25-9001.art12bis.0"]},
 "passages": ["…"]}

{"type": "ready", "facts": [{"question": "…", "answer": "…"}], "passages": ["…"],
 "reason": "settled" | "depth" | "ungrounded" | "no_passages" | "unavailable" | "error"}
```

| Field | What |
|---|---|
| `question.text`, `choices` | In the root's language. 2 to 4 short choices, or none with `free_text: true` |
| `question.why` | The rule that makes the fact matter, with references rendered from passage metadata. A question whose `why` cites no valid passage is never sent: it is dropped and asked again once, then the step is `ready` with `ungrounded` |
| `question.citations`, `question.passages` | What `why` cites, same shapes as `AnswerRecord` |
| `passages` | The passages the tree works with: send them back on the next call (and to the leaf's `solve`) |
| `facts` | The path's answers, oldest first: the leaf's `facts` |
| `reason` | Why `ready`: `settled` (the model says the facts settle the rule), `depth` (6 answers, no call made), `ungrounded`, `no_passages` (the first search found nothing), `unavailable` (no LLM or it failed), `error` |

Cost: the first node searches once (the Q&A rewrite and search for a question, the brief plan and
its queries for a brief, the finding's passages and its rule for a finding) and costs 2 calls;
every later node reuses the passages and costs 1, plus 1 for a dropped reply or a new search when
the answers move to a subject no passage covers (cap 3). The user's answers are put in the prompt
as their own statements, never among the passages, so they are never cited.

Cache: a `question`, `settled` or `depth` step is kept in memory, keyed on the root's text (a
finding's rule and issue included) and kind, the path's `(question_id, answer)` pairs, the
language and the corpus version (passage collection and model). The same root and path then cost
no call. Failures and fallbacks are never cached. Size and TTL: `INTERVIEW_CACHE_SIZE` (1024, 0
turns it off) and `INTERVIEW_CACHE_TTL_S` (3600).

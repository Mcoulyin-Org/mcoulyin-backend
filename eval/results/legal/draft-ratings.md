# Draft usability ratings (FR-7)

A human rating of the 8 brief drafts (`eval/legal/labels_briefs.jsonl`). The approach note quotes it.
Target: ≥ 6/8 rated **usable** ("usable with light edits").

How to produce the drafts (record mode, so re-reads cost no quota):

```bash
uv run python -m eval.legal.build_tasks
./run eval/legal/tasks_dev.json out/dev.json --record eval/legal/recordings
```

Read each draft in `out/dev.json` (and the brief tasks of the test split once P3 has run it).

## Scale

| Rating | Meaning |
|---|---|
| **usable** | A lawyer would send it after light edits: right document type and sections, the brief's facts used, every obligation sentence sourced, placeholders where facts are missing |
| **needs work** | Right document, but a missing core section, a wrong or unsourced obligation, or an invented fact |
| **unusable** | Wrong document type, refused, mostly unsourced, or states something the cited article does not say |

Also note: right template picked (trace `plan` step title), sections present out of the brief's
`required_sections`, expected obligations hit (from the score), placeholders correct (no invented names, amounts or dates).

## Ratings

Run label: `<label>`. Model: `<LLM_MODEL>`. Date: `<YYYY-MM-DD>`. Rater: `<github login>`.

| Brief | Lang | Template | Sections | Obligations hit | Placeholders OK | Rating | Main issue |
|---|---|---|---|---|---|---|---|
| brief_fr_01 | fr | | /7 | /5 | | | |
| brief_fr_02 | fr | | /9 | /8 | | | |
| brief_fr_03 | fr | | /8 | /7 | | | |
| brief_fr_04 | fr | | /7 | /4 | | | |
| brief_ar_01 | ar | | /7 | /5 | | | |
| brief_ar_02 | ar | | /7 | /6 | | | |
| brief_ar_03 | ar | | /8 | /6 | | | |
| brief_ar_04 | ar | | /4 | /4 | | | |

**Usable: _/8.** Obligations hit: _/45 (baseline before templates: 16/34 by (text, article) key).

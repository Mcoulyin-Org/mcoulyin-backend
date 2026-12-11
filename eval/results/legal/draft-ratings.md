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

Run label: `dev147` (main @ 2f76d31). Model: `openai/google/gemma-4-31B`. Date: `2026-12-11`. Rater: `AnisCHD`.

Sections counts a required section only when it has content. "+N empty" are headings whose body is
only a placeholder. Obligations hit are scored by (text, article) key.

| Brief | Lang | Template | Sections | Obligations hit | Placeholders OK | Rating | Main issue |
|---|---|---|---|---|---|---|---|
| brief_fr_01 | fr | `auto_entrepreneur_services` | 7/7 | 3/5 | yes | usable | Provider obligations list her tax and social-security duties, but not the deliverable, acceptance or ownership of the website |
| brief_fr_02 | fr | `public_procurement` | 6/9 (+3 empty) | 3/8 | yes | needs work | Paiement, Résiliation and Litiges are bare placeholders, and Pénalités gives no rate |
| brief_fr_03 | fr | `micro_import_supply` | 8/8 | 4/7 | yes | usable | 3 of 7 expected obligations missing; price left as placeholders (correct, the brief gives none) |
| brief_fr_04 | fr | `startup_investment` | 7/7 | 2/4 | mostly (assumes 2 founders) | needs work | Warranties never check the 35 employees and the 2023 creation date against the label criteria the brief wants to keep |
| brief_ar_01 | ar | | /7 | /5 | | pending P3 test run | |
| brief_ar_02 | ar | | /7 | /6 | | pending P3 test run | |
| brief_ar_03 | ar | `public_procurement` | 5/8 (+2 empty) | 2/6 | yes | needs work | التشغيل والإدماج المهني section missing; عقوبات التأخير and تسوية النزاعات are placeholders only |
| brief_ar_04 | ar | `startup_label_application` | 4/4 | 4/4 | yes | usable | Title says علامة where the brief says وسم |

**Usable: 3/6 dev drafts** (test split pending: at most 5/8, below the ≥ 6/8 target). Obligations hit:
18/34 on the dev briefs, test briefs pending (baseline before templates: 16/34 by (text, article) key).

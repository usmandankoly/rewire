# Annotation records

## Manual speech and language check

`manual_check_coded.csv` and `manual_check_scored.csv` hold the human manual
check of the automatic speech and language checks. Six videos per country were
watched (102 rows, 100 distinct videos; two videos were retrieved for more than
one country, marked in `duplicate_of`).

- `manual_check_coded.csv`: the coded human answers: `human_speech` (yes / no /
  music), `human_lang` (language codes joined by `+`, `?` when too vague to
  score), `lang_certain`, `in_country`, `daily_life`, `captions`,
  `duplicate_of`, and `raw_language`, the annotator's language entry as typed,
  from which `human_lang` was coded.
- `manual_check_scored.csv`: the same rows with the automatic results beside
  them, as written by `pipeline/score_manual_check.py` (speech detection, voice
  activity share, Whisper's original label, the majority language of the
  five-window check, and whether each was right).

**The free-text column is withheld.** The project files also have a
`raw_notes` column, the annotator's free-text notes on each video. The notes
describe video content, so that column has been removed from both files. Every
other column and every row is released unchanged. The complete files are in
the data deposit under restricted access
(`RESTRICTED_personal_data/docs/provenance/checks/`).

## Screening concordance

`concordance_by_region.csv`: percent agreement and Cohen's kappa between two
automated screeners on the same videos, the validated OpenAI baseline and the
locally served model, written by `pipeline/concordance_study.py` (one region,
200 videos). It is a model-to-model bridging check, not a human annotation
record. Counts only.

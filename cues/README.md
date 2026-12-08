# Cue files

- `generated/`: the 17 country-level files as written by the generator (GPT-4o-mini,
  4-6 October 2025), copied unchanged from the project folder's `countries/notes/`.
- `reviewed/`: the files the prompts use. Rebuilt on 15 November 2026 by
  `python -m rewire cues` as the generated files with the 24 corrections of
  Supplementary Table 3 applied (`table3_corrections.csv`). The reviewed files
  written on 21 October 2026, with their review log and the fingerprints of 20
  October, stayed on the project PC and could not be reached.
- `cue_change_log.csv`: each original and corrected cue, written by the same stage.
- `generated_fingerprints.sha256`: SHA-256 of the generated files used here.

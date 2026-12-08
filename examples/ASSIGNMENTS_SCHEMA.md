# Assignment file schema

`assignments_example.csv` is SYNTHETIC: it was drawn by the study's own
`rewire.design.assignments.draw` for the invented videos of `videos.csv`
(`python -B examples/make_sample.py`). The study's real file,
`artifacts/assignments.csv` (19,349 rows, one per sampled video), holds video
identifiers and is in the data deposit only; its SHA-256 is in
`data/DATA_INVENTORY.md`.

| Column | Type | Meaning |
|---|---|---|
| `video_id` | text | the video; one row per video |
| `stratum` | text | `<country>:<language bucket>`, lowercase |
| `label` | `positive` or `negative` | the reference label |
| `wording` | `A` or `B` | which of the two wordings of the definition, framing and header the video's prompts use |
| `alt_country` | text, lowercase | the other country used by the `mismatched_cue` and `wrong_country` prompts; never the video's own |

Invariants checked by `assignments.verify`: every video appears once; no video
is assigned its own country; within each stratum and label the two wordings
differ in count by at most one, and each alternative country is used equally
often (to within one).

Example row:

```csv
video_id,stratum,label,wording,alt_country
vid_0121,country01:english,negative,A,country03
```

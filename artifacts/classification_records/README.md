# Classification records

One row for every classification record of the four models: every attempt the
runner logged, in log order. Methods (Data availability) names the fields
released: prompt, wording, run, model, returned identifier, label and failure
type.

| Column | Meaning |
|---|---|
| `model` | the study's model name |
| `part` | `main` (with transcript), `transcript_removed`, `secondary` or `manipulation` |
| `video_id` | the video |
| `prompt` | one of the eight prompts (`PROMPT_NAMES` in `code/rewire/design/prompts.py`) |
| `wording` | the video's template wording, `A` or `B` (from `artifacts/assignments.csv`) |
| `run` | run number |
| `attempt` | attempt number within the record's key |
| `status` | `valid`, `failed`, `missing` (attempts exhausted) or `reopened` (a marker added to retry a call that a provider failure lost; `code/rewire/run/runner.py`) |
| `returned_identifier` | the model identifier the provider returned; empty when no reply arrived |
| `label` | `daily_life_vlog`, `not_daily_life_vlog`, or empty when the reply gave no valid label |
| `failure_type` | the parser or service failure (e.g. `invalid_json`, `cut_off`, `service_error`, `attempts_exhausted`); empty for a valid reply |

The tables were extracted from the runner's call logs
(`artifacts/calls_<model>.jsonl`), which are the inputs recorded in the
provenance of each `artifacts/scores_<model>.parquet`:

| File | Rows | Source call log SHA-256 |
|---|---:|---|
| `deepseek-v4.1-flash.csv` | 194,993 | `b68db7e0b912fb62c400943fd7fab6e657d7754ff2f715cf2a13990361196d7f` |
| `gpt-4o-mini.csv` | 195,051 | `f294977789d7bf6f59b0ece85e47fb234aa6eefbb3e7870f06caacb536141648` |
| `llama-3.3-70b.csv` | 197,267 | `1c0d44dc9a01af662810dd015279475da04b9e1099840ce53253c1bd9a013105` |
| `qwen3.5-35b-a3b.csv` | 206,330 | `67dfc08c76451e24f67900fd60cf111d20bb29bf05426787adc3987679ce08b2` |

The call logs themselves are not released here. They hold the models'
justifications, which can quote video text, and are available under
controlled access (Methods, Data availability). Nothing else from the logs is
included: no justification, error message, token count, timestamp,
response hash, or the manipulation check's `country_named` answer.

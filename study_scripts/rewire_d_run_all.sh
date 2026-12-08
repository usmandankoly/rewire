#!/usr/bin/env bash
# REWIRE-D, end to end. Run from ~/Documents/REWIRE.
#
#   bash rewire_d_run_all.sh             1  install, power, split, generate  -> stops for review
#   bash rewire_d_run_all.sh --reviewed  2  build, gate, plan, dry run       -> stops before sending
#   bash rewire_d_run_all.sh --send      3  launches classify in the background (~10 h)
#   bash rewire_d_run_all.sh --analyse   4  the result
#
# Every phase is safe to re-run and refuses to run before the one above it has.
# It writes only REWIRE-D paths and reads the main study without changing it.
set -uo pipefail
cd "$(dirname "$0")"
[ -d code/rewire ] || { echo "run this from the REWIRE directory"; exit 1; }
mkdir -p logs
PY="PYTHONPATH=code .venv/bin/python"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="logs/rewire_d_run_${STAMP}.log"

say()  { printf '%s\n' "$*" | tee -a "$LOG"; }
rule() { say "------------------------------------------------------------------------------"; }

step() {   # step <label> <command...>
  local label="$1"; shift
  rule; say "== $label"
  eval "$@" 2>&1 | tee -a "$LOG"
  local status=${PIPESTATUS[0]}
  if [ "$status" -ne 0 ]; then
    say ""; say "STOPPED at: $label (exit $status)"
    say "Nothing after this ran. The full log is $LOG"
    exit "$status"
  fi
}

PHASE="${1:-setup}"

# ---------------------------------------------------------------- phase 1: setup
if [ "$PHASE" = "setup" ]; then
  say "REWIRE-D phase 1 of 4: install, power, split, generate   ($(date -Iseconds))"
  if [ ! -f config/rewire_d.yaml ]; then
    INSTALLER="$(ls -1 rewire_stage2_m46_rewire_d_full.sh 2>/dev/null | head -1)"
    [ -n "$INSTALLER" ] || { say "config/rewire_d.yaml is absent and the module 46 installer is \
not in this folder. Put rewire_stage2_m46_rewire_d_full.sh here and run this again."; exit 1; }
    step "installing module 46" "bash $INSTALLER"
  else
    say "module 46 is already installed"
  fi
  step "1/9  power    sample sizes from the run's own intervals" "$PY -m rewire rewire_d power"
  step "2/9  split    the evaluation sample"                     "$PY -m rewire rewire_d split"
  step "3/9  generate drafting the cue files"                    "$PY -m rewire rewire_d generate"
  rule
  say "PHASE 1 DONE. $(ls -1 cues/d/*.json 2>/dev/null | wc -l) cue file(s) are in cues/d/."
  say ""
  say "NOW READ THEM. Every file is a DRAFT. Correct any item that is wrong, generic or not"
  say "something a transcript would carry, and record what you changed in the file's review"
  say "block. This is the only step no script can do for you, and it is the step that decides"
  say "whether this study is worth running."
  say ""
  say "Then:   bash rewire_d_run_all.sh --reviewed"
  exit 0
fi

# -------------------------------------------------------------- phase 2: gate it
if [ "$PHASE" = "--reviewed" ]; then
  say "REWIRE-D phase 2 of 4: build, gate, plan, dry run   ($(date -Iseconds))"
  [ -f sample/rewire_d_eval.csv ] || { say "sample/rewire_d_eval.csv is absent; run phase 1 \
first: bash rewire_d_run_all.sh"; exit 1; }
  ls -1 cues/d/*.json >/dev/null 2>&1 || { say "no cue file in cues/d/; run phase 1 first"; exit 1; }
  step "4/9  build    length matching to the NEW cue blocks" "$PY -m rewire rewire_d build"
  rule; say "== 5/9  gate     the cue files must be more country-specific than the originals"
  set +e
  eval "$PY -m rewire rewire_d gate" 2>&1 | tee -a "$LOG"
  GATE=${PIPESTATUS[0]}
  if [ "$GATE" -ne 0 ]; then
    rule
    say "THE GATE REFUSED THESE CUE FILES, and no call will be sent."
    say "Rewrite the files it named above, then run this phase again:"
    say "    bash rewire_d_run_all.sh --reviewed"
    exit 1
  fi
  step "6/9  plan     call volume and hours"            "$PY -m rewire rewire_d plan"
  step "7/9  dry run  the counts, sending nothing"      "$PY -m rewire rewire_d classify --dry-run"
  rule
  say "PHASE 2 DONE. The gate passed and nothing has been sent."
  say "When you are ready to spend the calls:   bash rewire_d_run_all.sh --send"
  exit 0
fi

# ------------------------------------------------------------- phase 3: send it
if [ "$PHASE" = "--send" ]; then
  say "REWIRE-D phase 3 of 4: classification   ($(date -Iseconds))"
  if [ ! -f results/rewire_d_gate.json ] || ! grep -q '"passed": true' results/rewire_d_gate.json; then
    say "the gate has not passed; run: bash rewire_d_run_all.sh --reviewed"; exit 1
  fi
  SET=""
  for VAR in OPENROUTER_API_KEY OPENAI_API_KEY ANTHROPIC_API_KEY; do
    [ -n "${!VAR:-}" ] && SET="$SET $VAR"
  done
  if [ -n "$SET" ]; then say "keys present in the environment:$SET"
  else say "NO API key is set in this shell. The hosted classifiers will fail."
       say "Set the one you need with:  read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY"
       say "Continuing anyway: a locally served classifier needs no key."; fi
  RUNLOG="logs/rewire_d_classify_${STAMP}.log"
  nohup env PYTHONPATH=code .venv/bin/python -m rewire rewire_d classify > "$RUNLOG" 2>&1 &
  say "launched in the background, pid $!"
  say "  progress:  tail -f artifacts/rewire_d_progress.log"
  say "  log:       tail -f $RUNLOG"
  say "It survives a closed terminal. About 10 h; the local classifier is the bottleneck."
  say "It is resumable: if it stops, run this phase again and it continues where it left off."
  say ""
  say "When it finishes:   bash rewire_d_run_all.sh --analyse"
  exit 0
fi

# ---------------------------------------------------------- phase 4: the result
if [ "$PHASE" = "--analyse" ]; then
  say "REWIRE-D phase 4 of 4: the result   ($(date -Iseconds))"
  ls -1 artifacts/calls_rewire_d_*.jsonl >/dev/null 2>&1 || { say "no REWIRE-D call log; run \
phase 3 first"; exit 1; }
  for F in artifacts/calls_rewire_d_*.jsonl; do
    say "  $(basename "$F"): $(wc -l < "$F") attempt record(s)"
  done
  step "8/9  analyse  the co-primary test" "$PY -m rewire rewire_d analyse"
  rule
  say "PHASE 4 DONE. Per-classifier results are in results/rewire_d_analysis_*.json"
  say ""
  say "How to read D1: it holds only if BOTH halves hold -- the recall difference above zero"
  say "with its interval excluding zero, AND the specificity difference no worse than -0.01."
  say "Both must hold, which is why no multiplicity correction is applied to them."
  exit 0
fi

say "unknown phase: $PHASE"
say "usage: bash rewire_d_run_all.sh [--reviewed|--send|--analyse]"
exit 2

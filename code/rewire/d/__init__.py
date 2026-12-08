"""REWIRE-D: the follow-up pilot on newly written cue files.

Everything this package does not contain, it reuses from the frozen main study:
length matching (design/blocks.py, the 10% rule), prompt building
(design/prompts.py), the call grid (run/grid.py), the runner and its append-only
attempt log, scoring, the stratum-weighted estimand (stats/estimand.py), the
channel bootstrap (stats/bootstrap.py) and the co-primary recall-superiority
with specificity-noninferiority test (analysis/confirmatory.py). Only the
development split, the differentiation gate and the measured-standard-error
power calculation are new.
"""

"""Post hoc contrasts, and the registered family without its gate.

NOT REGISTERED, and nothing here is confirmatory. The plan in
config/analysis.yaml under `exploratory` was written on 19 November 2026 after
examining GPT-4o-mini's registered results, and before any result existed for
the other three models. That ordering is worth stating and it is not
prospective pre-specification: the plan follows one model of four, and all
four belong to one study. What it buys is that replication in Qwen, Llama and
DeepSeek is examined under a plan that was fixed and dated beforehand.

Two families, each corrected by Holm at the registered alpha, with no
correction spanning them -- which is itself a limitation of the exploratory
analysis and is stated rather than hidden:

  contrasts   Three paired comparisons the registered design does not make.
              Each carries ONE P value, from its recall difference, which is
              the convention the registered non-primary tests use. The
              specificity difference is reported as an estimate with an
              interval; its P value is stored for completeness and enters no
              family and no decision.

  ungated     Holm over the six registered experimental tests with the
              gatekeeping removed. It reads the P values the analyse stage
              recorded and does not recompute them, so an ungated decision can
              never disagree with the registered estimate beside it. The
              registered decisions are not touched: they stay in
              results/analysis_<model>.json with tested false.

The bootstrap draws are the same ones the registered tests used, because the
frames come from the same named streams. A contrast's interval is therefore
comparable with a registered test's interval rather than being a second,
independent resampling of the same videos.

Matrix rows: none. This is an addition to the record, not a registered row.
"""
from __future__ import annotations

from rewire.analysis import descriptives
from rewire.stats import multiplicity, tests

POSITIVE, NEGATIVE = descriptives.POSITIVE, descriptives.NEGATIVE


def plan(settings: dict) -> dict:
    """The recorded exploratory plan, or a refusal if it is not configured."""
    spec = settings.get("exploratory")
    if not spec:
        raise ValueError("config/analysis.yaml has no exploratory block, so there is no "
                         "recorded plan to run; this stage refuses to invent one")
    for key in ("specified_on", "motivated_by", "alpha_one_sided", "contrasts", "ungated_family"):
        if key not in spec:
            raise ValueError(f"the exploratory plan is missing {key!r}; it must say when it was "
                             f"written, what motivated it, and exactly what it tests")
    return spec


def paired_contrasts(videos, score_matrix, settings: dict, seed: int) -> dict:
    """The planned contrasts, Holm-corrected among themselves."""
    spec = plan(settings)
    _, per_class = descriptives.class_frames(videos, score_matrix, settings, seed)
    n_strata = int(videos["stratum"].nunique())
    results: dict[str, dict] = {}
    for name, contrast in spec["contrasts"].items():
        out = {"name": contrast["name"], "a": contrast["a"], "b": contrast["b"],
               "question": contrast.get("question", "")}
        absent = sorted({p for label in (POSITIVE, NEGATIVE)
                         for p in (contrast["a"], contrast["b"])
                         if p not in per_class[label]["frame"].columns})
        if absent:
            # One contrast's prompt being absent must not cost the others. The
            # refused contrast leaves the Holm family, which changes the family's
            # size, so the stage says which contrasts the correction covered.
            out["refused"] = f"the scores do not hold {absent}"
            results[name] = out
            continue
        for label, kind, sign in ((POSITIVE, "recall", 1.0), (NEGATIVE, "specificity", -1.0)):
            side = per_class[label]
            out[kind] = tests.paired_comparison(
                side["frame"][contrast["a"]].to_numpy(),
                side["frame"][contrast["b"]].to_numpy(),
                side["stratum"], side["channel"], side["weights"], n_strata,
                null_value=0.0, level=settings["interval_level"],
                chunk=settings["bootstrap_chunk"], sign=sign)
        out["p_value"] = out["recall"].p_value       # the recall difference carries the contrast
        results[name] = out
    tested = {name: results[name]["p_value"] for name in results if "refused" not in results[name]}
    decisions = multiplicity.holm(tested, spec["alpha_one_sided"])
    for name in tested:
        results[name]["decision"] = decisions[name]
    return results


def ungated(analysis: dict, settings: dict) -> dict:
    """Holm over the registered experimental tests, with the gate removed.

    `analysis` is the analyse stage's own record. Its P values are used as
    recorded; nothing is recomputed here.
    """
    spec = plan(settings)
    wanted = list(spec["ungated_family"])
    missing = [name for name in wanted if name not in analysis.get("experimental", {})]
    if missing:
        raise ValueError(f"the analysis record holds no result for {missing}, so the ungated "
                         f"family cannot be formed")
    p_values = {name: analysis["experimental"][name]["p_value"] for name in wanted}
    decisions = multiplicity.holm(p_values, spec["alpha_one_sided"])
    out = {}
    for name in wanted:
        registered = analysis["experimental"][name]["decision"]
        out[name] = {"p_value": p_values[name],
                     "recall_difference": analysis["experimental"][name]["recall"]["estimate"],
                     "recall_low": analysis["experimental"][name]["recall"]["low"],
                     "recall_high": analysis["experimental"][name]["recall"]["high"],
                     "specificity_difference": analysis["experimental"][name]["specificity"]["estimate"],
                     "ungated": decisions[name],
                     "registered_tested": registered["tested"],
                     "registered_holds": registered["holds"]}
    return out


def summary_rows(model: str, contrasts: dict, ungated_results: dict) -> list[dict]:
    rows = []
    for name, result in contrasts.items():
        if "refused" in result:          # it left the family; it has no decision to report
            continue
        decision = result["decision"]
        rows.append({"model": model, "family": "contrast", "id": name, "label": result["name"],
                     "a": result["a"], "b": result["b"],
                     "recall_difference": result["recall"].estimate,
                     "recall_low": result["recall"].low, "recall_high": result["recall"].high,
                     "specificity_difference": result["specificity"].estimate,
                     "specificity_low": result["specificity"].low,
                     "specificity_high": result["specificity"].high,
                     "p_value": result["p_value"], "threshold": decision.threshold,
                     "holds_in_exploratory_family": decision.holds,
                     "registered": False})
    for name, result in ungated_results.items():
        rows.append({"model": model, "family": "ungated", "id": name, "label": "",
                     "a": "", "b": "",
                     "recall_difference": result["recall_difference"],
                     "recall_low": result["recall_low"], "recall_high": result["recall_high"],
                     "specificity_difference": result["specificity_difference"],
                     "specificity_low": None, "specificity_high": None,
                     "p_value": result["p_value"],
                     "threshold": result["ungated"].threshold,
                     "holds_in_exploratory_family": result["ungated"].holds,
                     "registered": True})
    return rows

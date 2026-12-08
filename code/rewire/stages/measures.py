"""python -m rewire measures: check the country measures (A13-A14; T7 input).

READS measures/cfst.csv, measures/language_resource.csv,
measures/local_languages.csv and the sample. WRITES tables/supp_table10_cfst.csv,
tables/language_resource_by_stratum.csv and results/measures_report.json, with
provenance.

The values were computed on 19 October 2026 by s03_cfst.py on the project PC
and transcribed from the run record. The stage checks that they reproduce the
summary figures the record states (config/measures.yaml) and that every
stratum the tests need has its value.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import pearsonr, spearmanr

from rewire import config, provenance
from rewire.data import load


def checks(cfst: pd.DataFrame, languages: pd.DataFrame, local: pd.DataFrame,
           countries: list[str], english_countries: list[str], local_countries: list[str],
           expected: dict) -> list[tuple[str, bool, str]]:
    out = []
    want = expected["cfst"]
    out.append(("a value for every study country",
                sorted(cfst["country"]) == sorted(countries) and cfst["cfst"].notna().all(),
                f"{len(cfst)} rows for {len(countries)} countries"))
    missing_english = sorted(set(english_countries) - set(cfst["country"]))
    out.append(("every English stratum has a value (cultural-distance test)", not missing_english,
                "missing: " + (", ".join(missing_english) or "none")))
    published = cfst.dropna(subset=["cfst_published_2020"])
    out.append(("countries with a published 2020 value", len(published) == want["published_countries"],
                f"{len(published)}, expected {want['published_countries']}"))
    rho = spearmanr(published["cfst"], published["cfst_published_2020"]).statistic
    r = pearsonr(published["cfst"], published["cfst_published_2020"]).statistic
    out.append(("Spearman with the 2020 values", round(float(rho), 2) == want["spearman_with_2020"],
                f"{rho:.4f}, record {want['spearman_with_2020']}"))
    out.append(("Pearson with the 2020 values", round(float(r), 2) == want["pearson_with_2020"],
                f"{r:.4f}, record {want['pearson_with_2020']}"))
    low = cfst.loc[cfst["cfst"].idxmin()]
    high = cfst.loc[cfst["cfst"].idxmax()]
    out.append(("lowest value", (low["country"], round(float(low["cfst"]), 3)) ==
                (want["lowest"]["country"], want["lowest"]["value"]),
                f"{low['country']} {low['cfst']:.4f}, record {want['lowest']}"))
    out.append(("highest value", (high["country"], round(float(high["cfst"]), 3)) ==
                (want["highest"]["country"], want["highest"]["value"]),
                f"{high['country']} {high['cfst']:.4f}, record {want['highest']}"))
    difference = (cfst["cfst_pairwise"] - cfst["cfst"]).abs()
    largest = cfst.loc[difference.idxmax()]
    out.append(("largest difference between the two versions",
                (largest["country"], round(float(difference.max()), 3)) ==
                (want["largest_pairwise_difference"]["country"], want["largest_pairwise_difference"]["value"]),
                f"{largest['country']} {difference.max():.4f}, record {want['largest_pairwise_difference']}"))
    codes = set(local["language_code"]) | {"en"}
    out.append(("languages", len(codes) == expected["languages"] and codes <= set(languages["language_code"]),
                f"{len(codes)}, record {expected['languages']}"))
    out.append(("every local stratum has a language", sorted(local["country"]) == sorted(local_countries),
                f"{len(local)} for {len(local_countries)} local strata"))
    classes = sorted(set(languages[languages["language_code"].isin(codes)]["joshi_class"]))
    out.append(("resource classes present", classes == expected["classes_present"],
                f"{classes}, record {expected['classes_present']}"))
    return out


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]).resolve() if "--root" in argv else config.REPO_ROOT
    paths = config.load("paths", root / "config")
    study = config.load("study", root / "config")
    expected = config.load("measures", root / "config")
    master = load.load_master(root, paths)
    sample = load.load_sample(root, paths)
    load.require(master, sample, load.expected_from_config(study))

    folder = root / paths["measures"]
    cfst = pd.read_csv(folder / "cfst.csv")
    languages = pd.read_csv(folder / "language_resource.csv")
    local = pd.read_csv(folder / "local_languages.csv")
    primary = sample[sample["tier"] == "primary"]
    strata = sorted(primary["stratum"].unique())
    countries = sorted(primary["country"].str.lower().unique())
    english = sorted(s.split(":")[0] for s in strata if s.endswith(":english"))
    local_strata = sorted(s.split(":")[0] for s in strata if s.endswith(":local"))

    out, failures = [], []
    say = out.append
    say("[1] Cultural distance (CFst) and language resources: checks against the run record")
    for name, ok, detail in checks(cfst, languages, local, countries, english, local_strata, expected):
        say(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            failures.append(name)
    say(f"  English strata (cultural-distance test): {len(english)}; local strata: {len(local_strata)}")

    tables = root / paths["tables"]
    results = root / paths["results"]
    tables.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    inputs = [folder / "cfst.csv", folder / "language_resource.csv", folder / "local_languages.csv"]
    table10 = tables / "supp_table10_cfst.csv"
    cfst.sort_values("cfst").to_csv(table10, index=False)
    by_stratum = pd.DataFrame(
        [{"stratum": s, "language_code": "en" if s.endswith(":english")
          else local.set_index("country")["language_code"].get(s.split(":")[0])} for s in strata])
    by_stratum = by_stratum.merge(languages, on="language_code", how="left")
    by_stratum_path = tables / "language_resource_by_stratum.csv"
    by_stratum.to_csv(by_stratum_path, index=False)
    report = results / "measures_report.json"
    with open(report, "w", encoding="utf-8") as handle:
        json.dump({"failures": failures, "english_strata": english, "local_strata": local_strata}, handle, indent=1)
        handle.write("\n")
    for path in (table10, by_stratum_path, report):
        provenance.record(path, "measures", inputs, root)
    say("  written: supp_table10_cfst.csv, language_resource_by_stratum.csv, measures_report.json")
    say("RESULT: " + ("PASSED" if not failures else "FAILED: " + "; ".join(failures)))
    print("\n".join(out))
    return 1 if failures else 0

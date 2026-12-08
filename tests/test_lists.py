"""The lists and the guidance-check figures of Supplementary Methods 5."""
from pathlib import Path

from rewire.design import lists

ROOT = Path(__file__).resolve().parents[1]
CHECK = lists.guidance_check(ROOT / "lists" / "guidance_check.csv")


def test_guidance_check_figures_of_the_supplement():
    # SM5: 26 candidates, agreement on 24 (92%; kappa 0.71), five removed, 21 kept.
    assert CHECK.n_candidates == 26 and CHECK.n_agreed == 24
    assert round(100 * CHECK.agreement) == 92
    assert round(CHECK.kappa, 2) == 0.71
    assert CHECK.n_removed == 5 and CHECK.n_kept == 21


def test_guidance_list_is_the_kept_items_in_order():
    lists.check_kept_list(CHECK, ROOT / "lists" / "generic_guidance.txt")


def test_filler_has_forty_statements_and_a_fixed_order():
    filler = lists.load_items(ROOT / "lists" / "neutral_filler.txt")
    assert len(filler) == 40
    assert filler[0].startswith("Water freezes") and filler[-1] == "Oxygen is needed for combustion."


def test_no_list_item_names_a_country_or_language_of_the_study():
    # Guidance and filler items name no country, language, practice or place (SM5).
    import csv
    with open(Path(__file__).parent / "fixtures" / "sampled_positives.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    names = {row["country"] for row in rows} | {row["language"] for row in rows}
    text = " ".join(lists.load_items(ROOT / "lists" / "generic_guidance.txt")
                    + lists.load_items(ROOT / "lists" / "neutral_filler.txt"))
    for name in names:
        assert name not in text, name

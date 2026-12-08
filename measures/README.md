# Country measures

Values computed on 19 October 2026 on the project PC by `s03_cfst.py`
(Supplementary Methods 8) and transcribed here from the run record in the study
notebook; the output files themselves stayed on the project PC.

- `cfst.csv`: cultural distance from the United States (CFst). `cfst` is the
  registered value (57 items answered in all 18 countries); `cfst_pairwise` uses
  every item answered by both countries (sensitivity); `cfst_published_2020` is
  the value of Muthukrishna et al. (2020), where one exists.
- `language_resource.csv`: Joshi et al. (2020) class of each input language.
- `local_languages.csv`: the language of each country's local-language stratum.

`python -m rewire measures` checks these against the summary figures the record
states (correlations with the 2020 values, range, largest pairwise difference).

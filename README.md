# Institutional Generative AI Policy Awareness and Students’ Ethical Responsibility Orientations in Higher Education

## Overview

Computational scripts and statistical outputs supporting the study *Institutional Generative AI Policy Awareness and Students’ Ethical Responsibility Orientations in Higher Education: Evidence from a Global Survey*.

The study examines reported institutional policy awareness in relation to lecturer consultation, disclosure of ChatGPT assistance, reporting unethical use and personal information protection.

## Dataset

Public secondary survey data from the 2024–2025 academic year (22,963 respondents across 120 countries and territories), Mendeley Data, Version 2: https://doi.org/10.17632/nv2343nwsb.2. Follow [dataset preparation instructions](data/README.md).

## Analytical methods and execution

Use Python 3.13.5 and install the dependencies listed in `requirements.txt` (versions recorded in the packaging environment). From the repository root:

```sh
python -m pip install -r requirements.txt
```

Run the relevant scripts individually from the repository root using `python scripts/<filename>.py`. The ordinal and institutional fixed effects analyses can be computationally intensive. Existing CSVs are included; running scripts may overwrite them. Keep a separate copy if needed.

| Script | Analysis / output in `results/` |
|---|---|
| `observation10.py` | Respondent profile (`obs10_profile.csv`) |
| `observation15.py` | Primary OLS contrasts, Holm adjustment across 12 tests (`obs15_primary_contrasts.csv`) |
| `country_of_study_analysis.py` | Alternative country eligibility, largest-country exclusion, no student covariates and binary agreement (`country_of_study_regression.csv`) |
| `country_of_study_diagnostics.py` | Complete-case diagnostics and country comparisons (`country_of_study_missingness.csv`, `country_of_study_comparisons.csv`) |
| `observation9.py` | Nonresponse and inverse probability weighting (`obs9_*.csv`) |
| `reproduce_institutional.py` | Institutional name group fixed effects (`institutional_reproduced.csv`); compares with archived `institutional_sensitivity_verified.csv` |
| `observation11.py` | Alternative covariates (`obs11_covariates.csv`) |
| `observation12_fast.py` | Ordinal models, cumulative threshold models and joint diagnostics for all four outcomes (`obs12_complete_*.csv`) |
| `observation18.py` | Geographical comparisons (`obs18_*.csv`); also regenerates Figure 2 locally |

The primary country variable is Q4 (country of study). Institutional name groups are not independently verified institutions. The analyses concern associations and normative endorsement, not causal effects or observed ethical conduct.

## Repository organisation

- `data/`: source and preparation instructions.
- `scripts/`: analytical Python scripts.
- `results/`: existing aggregate statistical outputs.
- `requirements.txt`: Python dependencies.

The scripts have been adapted to use repository-relative paths. The archived CSVs have been retained unchanged. No statistical models were rerun during packaging; the adapted scripts were checked for Python syntax, not end-to-end execution. The repository documents the existing computational analyses rather than providing an independently validated reproduction of every manuscript table.

## Citation and licence

Acknowledge the associated study and cite the original survey dataset: https://doi.org/10.17632/nv2343nwsb.2.

The computational scripts are offered under the MIT Licence, subject to the study authors’ approval. The original survey dataset remains subject to its own terms and is not included.

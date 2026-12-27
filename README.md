# Liquidity recovery under incomplete trading observations

**Duration-dependent liquidity recovery under incomplete trading observations: Semi-Markov estimation and sharp partial identification of predictive risk**

Tulasi Dahal and Kishor Basyal · Volcus Soft, Bhaktapur, Nepal

An absent record leaves activity unresolved. How far can the relative accuracy of two forecasts move if each missing date must have the same value in every overlapping window? This package answers that question for first and sustained recovery. It also estimates changes in switching probability as an episode ages.

## Start with a shared missing date

Use Python 3.12 from the repository root. Create an environment with `python -m venv .venv`. Activate it with `source .venv/bin/activate` on Unix or `.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install -e ".[dev]"
python examples/shared.py
python -m pytest -q
python -m liquidity_duration verify --output build/checks
python -m liquidity_duration demo --output build/example
```

The example prints `(0.0, 0.0)`. In LL?AAL, both low-state origins recover within four dates exactly when the missing date is active. The two models exchange probabilities across origins. Optimizing each label separately gives a total loss difference between −1 and 1. Every common completion gives zero.

Verification prints enumeration counts, checks archived summaries and writes LaTeX fragments and plots. The demo fits models to an artificial ledger. Choose a fresh directory for every run. Keep the repository checkout for the reference files. No private inputs are needed for these commands.

## Reading the implementation

| Paper | Module under src/liquidity_duration | Evidence |
|---|---|---|
| Sections 3–4 | primary, recovery, forward | Independent ledger implementation, conditional likelihood and matched hazards |
| Proposition 5.1 | verify_paths, paths_simulation | Direct completion checks and simulations |
| Theorem 5.2 | recovery, verify_recovery | Exact shared-history endpoints and independent enumeration |
| Proposition 5.4 and Corollary 5.5 | verify_certificate, recovery | Integer disagreement checks and equality certificate |
| Proposition 5.6 | certificate | Rational grid and conditional bounds from summaries |
| Tables 2–3 | paths_simulation, hazard_simulation | Seeded replacement experiments |
| Primary analysis, Tables 1 and 4–8, Figures 1–3 | audit, reference/primary | Retained aggregate evidence, partial checks only |
| Tables 9–13 and Figures 4–5 | volume, compare, check_crossing, report, revision_tables | Separate reported-volume study and plot generation |
| Table S1 | supplement/Threshold_Sensitivity.tex | Historical unmatched sensitivity table |

See [methods](docs/methods.md), [execution and results](docs/reproduction.md), [access policy](docs/data.md) and [release instructions](docs/release.md). The public checks cannot recreate the original transaction capture. Report software issues through the repository following [CONTRIBUTING.md](CONTRIBUTING.md). For access questions contact the corresponding author through the paper. Cite this software using CITATION.cff and cite the manuscript separately.

Laganisutra.com funded the study and facilitated data access. Tulasi Dahal owns Laganisutra.com. The manuscript discloses ChatGPT assistance including software development and Gemini review. This repository preparation also used AI assistance. Scientific responsibility rests with the authors.

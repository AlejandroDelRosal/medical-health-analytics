# Survival Analysis

Kaplan-Meier estimation, the log-rank test and Cox proportional hazards regression, implemented from scratch and applied to a real breast cancer trial, with the model's central assumption tested rather than assumed.

Survival data cannot be handled by ordinary regression because most patients are still alive when the study ends. Their outcome is not missing, it is censored: known to exceed the observation time. Every estimator here is built around that fact.

## Data

German Breast Cancer Study Group trial 2 (Schumacher et al., J. Clin. Oncol. 12(10), 2086-2093, 1994): 686 node-positive breast cancer patients randomized to hormone therapy or not, followed for recurrence-free survival. 299 recurrences observed, 387 patients censored, so 56 percent of the cohort would be discarded by any method that cannot use incomplete follow-up.

## What is implemented

- **Kaplan-Meier estimator** with Greenwood variance and log-log confidence bands, which stay inside [0, 1] where a naive normal interval would not.
- **Log-rank test** comparing survival curves through the observed-minus-expected death count at every event time.
- **Cox proportional hazards** fitted by Newton-Raphson on the partial likelihood, with **Efron's correction for tied event times**. Ties matter here because survival is recorded in whole days, and Breslow's simpler correction biases coefficients toward zero when they are common.
- **Concordance index** for discrimination.
- **Grambsch-Therneau test** of the proportional hazards assumption from scaled Schoenfeld residuals.

The partial likelihood conditions the baseline hazard away entirely, which is why Cox regression is usable on clinical data: covariate effects are estimated without assuming any shape for the underlying survival distribution.

## Validation

9 tests, each checking an estimator against `lifelines` on the same real data:

| Quantity | Agreement |
|---|---|
| Kaplan-Meier survival curve | 1e-12 |
| Greenwood confidence bands | 1e-9 |
| Median survival | exact |
| Log-rank statistic and p-value | 1e-9 |
| Cox coefficients | 1e-5 |
| Cox standard errors | 1e-4 relative |
| Cox partial log-likelihood | 1e-8 relative |
| Concordance index | 1e-4 |
| Proportional hazards test | 5e-3, same conclusions |

The Cox fit converges in 7 Newton iterations.

Two of these tolerances are looser than the rest for reasons worth stating. The concordance index differs because the two implementations credit the 32 pairs of deaths sharing an event time differently, out of 133,030 comparable pairs; tie handling there is a convention rather than a fixed definition. The proportional hazards p-values differ most for the covariate whose test statistic is smallest, where the p-value is most sensitive to small numerical differences.

### A diagnostic that was wrong before it was right

The first version of the proportional hazards test correlated **raw** Schoenfeld residuals with event time. On this dataset it reported that the assumption was violated for hormone therapy at p < 0.0001, which would have invalidated the study's main result.

It was wrong. Raw residuals have a variance that changes over follow-up as the composition of the risk set shifts, so correlating them with time produces false positives. Scaling by the full estimated covariance matrix, as Grambsch and Therneau specify, gives p = 0.82 for the same covariate, and agrees with the reference implementation across all six.

Two things caught it: fitting the model separately in early and late follow-up showed a stable hazard ratio (0.710 against 0.700), which is not what a real violation looks like, and the reference implementation disagreed. A test now pins the corrected behaviour.

## Results

Hormone therapy is associated with a median recurrence-free survival of 2018 days against 1528 without, a difference of roughly 16 months.

![Survival curves](figures/survival_by_treatment.png)

Log-rank test, unadjusted: chi-squared = 8.565, **p = 0.0034**.

Cox regression, adjusting for tumour characteristics:

| Covariate | Hazard ratio | 95% CI | p |
|---|---|---|---|
| hormone therapy | **0.706** | [0.549, 0.908] | 0.0066 |
| positive lymph nodes (per node) | 1.051 | [1.036, 1.067] | <0.0001 |
| progesterone receptor (per fmol) | 0.997 | [0.996, 0.998] | <0.0001 |
| tumour size (per mm) | 1.008 | [1.000, 1.016] | 0.0395 |
| oestrogen receptor (per fmol) | 1.000 | [0.999, 1.001] | 0.6724 |
| age (per year) | 1.000 | [0.988, 1.012] | 0.9859 |

![Hazard ratios](figures/hazard_ratios.png)

Hormone therapy is associated with a **29 percent lower recurrence hazard**, and the effect survives adjustment: it is not explained by treated patients having less advanced disease. Nodal involvement is the strongest prognostic factor, each additional positive node raising the hazard by 5 percent. Concordance index 0.683.

**The assumption behind those numbers holds for the treatment variable** (p = 0.82) but is **violated for age** (p = 0.0055). Age therefore has no single hazard ratio: its effect changes over follow-up, and the value reported above is an average across the observation period rather than a constant. Since age is not the exposure of interest and its unadjusted effect is null, this does not undermine the treatment estimate, but reporting the hazard ratio for age without that caveat would be wrong.

## Layout

```
estimators/
    kaplan_meier.py   survival curve, Greenwood variance, log-log bands
    logrank.py        two-sample comparison of survival curves
    cox.py            partial likelihood with Efron ties, Newton-Raphson, concordance
    diagnostics.py    scaled Schoenfeld residuals, Grambsch-Therneau test
validation/           every estimator checked against lifelines on the same data
study_data.py         the trial cohort
study.py              the clinical analysis and figures
```

## Running it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python study.py
```

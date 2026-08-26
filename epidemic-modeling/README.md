# Epidemic Modeling: SIR Dynamics

A compartmental epidemic model fit to a real, widely cited outbreak dataset, with an analytic result cross-checked against direct numerical integration.

## Data

The 1978 influenza outbreak at a British boarding school (British Medical Journal 1978, 1(6112), p. 587): 763 boys, one initially infective, with the daily number confined to bed recorded for 14 days. This is one of the most widely used real datasets in mathematical epidemiology for fitting the SIR model.

## Method

The SIR model partitions the population into susceptible, infected, and recovered compartments:

```
dS/dt = -beta * S * I / N
dI/dt =  beta * S * I / N - gamma * I
dR/dt =  gamma * I
```

integrated numerically with `scipy.integrate.solve_ivp` (Runge-Kutta 4/5). The transmission rate beta and recovery rate gamma are fit to the real daily infected counts by nonlinear least squares (`scipy.optimize.curve_fit`), with parameter uncertainties from the fit covariance matrix.

The basic reproduction number `R0 = beta / gamma` determines the eventual attack rate through the final size relation (Kermack & McKendrick, Proc. R. Soc. A 115, 700-721, 1927):

```
1 - s_inf = 1 - exp(-R0 * (1 - s_inf))
```

This analytic asymptotic result is checked against a direct long-horizon numerical integration of the ODE system as an independent consistency test.

## Results

| Parameter | Value |
|---|---|
| beta (transmission rate) | 1.959 +/- 0.034 / day |
| gamma (recovery rate) | 0.473 +/- 0.019 / day |
| R0 | 4.14 |
| Fit quality (R-squared) | 0.9667 |
| Predicted final attack rate | 98.3% of 763 boys |

![SIR fit](results/sir_fit.png)

The fitted R0 of 4.14 is consistent with the severity of the real outbreak, in which nearly the entire school was affected within two weeks. The analytic final-size prediction (98.3%) matches a direct 500-day numerical integration of the fitted model to within 0.1 percentage points, confirming the two independent calculations agree.

## Contents

- `src/sir_model.py`: SIR ODE system, basic reproduction number, analytic final size relation
- `src/fitting.py`: nonlinear least-squares calibration to real outbreak data
- `src/boarding_school_data.py`: the real 1978 dataset
- `tests/`: validates parameter recovery on synthetic data, population conservation, the epidemic threshold, and the final-size relation against direct integration

## Running it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m analysis.run_analysis
```

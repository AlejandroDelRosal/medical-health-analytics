from __future__ import annotations

import numpy as np
from scipy import stats


def kaplan_meier(durations, observed):
    """Nonparametric survival curve (Kaplan & Meier, JASA 53(282), 457-481, 1958).

    At each time where a death is observed, the survival probability is
    multiplied by the fraction of the risk set that survived it. Censored
    subjects contribute to the risk set up to their censoring time and then
    leave without producing a step, which is what lets the estimator use
    incomplete follow-up rather than discard it.
    """
    durations = np.asarray(durations, dtype=float)
    observed = np.asarray(observed).astype(bool)

    event_times = np.unique(durations[observed])
    survival = np.ones(len(event_times))
    at_risk_counts = np.empty(len(event_times))
    death_counts = np.empty(len(event_times))

    running = 1.0
    for index, time in enumerate(event_times):
        at_risk = (durations >= time).sum()
        deaths = ((durations == time) & observed).sum()
        running *= 1 - deaths / at_risk
        survival[index] = running
        at_risk_counts[index] = at_risk
        death_counts[index] = deaths

    return event_times, survival, at_risk_counts, death_counts


def greenwood_standard_error(survival, at_risk, deaths):
    """Greenwood's formula for the variance of the Kaplan-Meier estimate."""
    increments = deaths / (at_risk * (at_risk - deaths))
    cumulative = np.cumsum(np.where(np.isfinite(increments), increments, 0.0))
    return survival * np.sqrt(cumulative)


def survival_confidence_interval(survival, standard_error, confidence: float = 0.95):
    """Interval on the log-log scale, which keeps the bounds inside [0, 1]."""
    level = stats.norm.ppf(0.5 + confidence / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_survival = np.log(survival)
        spread = level * standard_error / (survival * np.abs(log_survival))
        lower = survival ** np.exp(spread)
        upper = survival ** np.exp(-spread)
    return np.clip(lower, 0, 1), np.clip(upper, 0, 1)


def median_survival_time(event_times, survival) -> float:
    below_half = np.where(survival <= 0.5)[0]
    if len(below_half) == 0:
        return float("inf")
    return float(event_times[below_half[0]])

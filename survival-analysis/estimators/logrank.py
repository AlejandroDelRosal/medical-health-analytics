from __future__ import annotations

import numpy as np
from scipy import stats


def logrank_test(durations_a, observed_a, durations_b, observed_b):
    """Compare two survival curves (Mantel, Cancer Chemother. Rep. 50, 163, 1966).

    At every distinct event time the number of deaths in group A is compared
    with the number expected if both groups shared one survival curve. The
    test statistic is the squared total discrepancy over its variance, which
    is chi-squared with one degree of freedom under that null.
    """
    durations_a, durations_b = np.asarray(durations_a, float), np.asarray(durations_b, float)
    observed_a = np.asarray(observed_a).astype(bool)
    observed_b = np.asarray(observed_b).astype(bool)

    event_times = np.unique(
        np.concatenate([durations_a[observed_a], durations_b[observed_b]])
    )

    observed_minus_expected = 0.0
    variance = 0.0
    for time in event_times:
        at_risk_a = (durations_a >= time).sum()
        at_risk_b = (durations_b >= time).sum()
        at_risk = at_risk_a + at_risk_b
        deaths_a = ((durations_a == time) & observed_a).sum()
        deaths = deaths_a + ((durations_b == time) & observed_b).sum()
        if at_risk < 2 or deaths == 0:
            continue

        observed_minus_expected += deaths_a - deaths * at_risk_a / at_risk
        variance += (
            deaths * (at_risk_a / at_risk) * (at_risk_b / at_risk) * (at_risk - deaths) / (at_risk - 1)
        )

    if variance == 0:
        return 0.0, 1.0
    statistic = observed_minus_expected**2 / variance
    return float(statistic), float(stats.chi2.sf(statistic, df=1))

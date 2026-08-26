"""Every estimator here is checked against lifelines on the same real data."""

from __future__ import annotations

import numpy as np
import pytest
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test as lifelines_logrank
from lifelines.utils import concordance_index as lifelines_concordance

from estimators.kaplan_meier import (
    kaplan_meier,
    greenwood_standard_error,
    survival_confidence_interval,
    median_survival_time,
)
from estimators.logrank import logrank_test
from estimators.cox import fit_cox, concordance_index
from estimators.diagnostics import proportional_hazards_test
from study_data import load_study_data, COVARIATES


@pytest.fixture(scope="module")
def data():
    return load_study_data()


def test_kaplan_meier_matches_lifelines(data):
    ours_times, ours_survival, _at_risk, _deaths = kaplan_meier(data["time"], data["cens"])

    fitter = KaplanMeierFitter().fit(data["time"], data["cens"])
    reference = fitter.survival_function_at_times(ours_times).to_numpy()

    np.testing.assert_allclose(ours_survival, reference, atol=1e-12)


def test_greenwood_confidence_bands_match_lifelines(data):
    times, survival, at_risk, deaths = kaplan_meier(data["time"], data["cens"])
    standard_error = greenwood_standard_error(survival, at_risk, deaths)
    lower, upper = survival_confidence_interval(survival, standard_error)

    fitter = KaplanMeierFitter().fit(data["time"], data["cens"])
    reference = fitter.confidence_interval_.loc[times]

    np.testing.assert_allclose(lower, reference.iloc[:, 0].to_numpy(), atol=1e-9)
    np.testing.assert_allclose(upper, reference.iloc[:, 1].to_numpy(), atol=1e-9)


def test_median_survival_matches_lifelines(data):
    times, survival, _at_risk, _deaths = kaplan_meier(data["time"], data["cens"])
    fitter = KaplanMeierFitter().fit(data["time"], data["cens"])
    assert median_survival_time(times, survival) == pytest.approx(fitter.median_survival_time_)


def test_logrank_matches_lifelines(data):
    treated = data[data["horTh_yes"] == 1]
    untreated = data[data["horTh_yes"] == 0]

    statistic, p_value = logrank_test(
        treated["time"], treated["cens"], untreated["time"], untreated["cens"]
    )
    reference = lifelines_logrank(
        treated["time"], untreated["time"], treated["cens"], untreated["cens"]
    )

    assert statistic == pytest.approx(reference.test_statistic, rel=1e-9)
    assert p_value == pytest.approx(reference.p_value, rel=1e-7)


def test_cox_coefficients_match_lifelines(data):
    design = data[COVARIATES].to_numpy(float)
    ours = fit_cox(design, data["time"].to_numpy(), data["cens"].to_numpy(), COVARIATES)

    fitter = CoxPHFitter().fit(data[COVARIATES + ["time", "cens"]], duration_col="time", event_col="cens")
    reference = fitter.params_[COVARIATES].to_numpy()

    np.testing.assert_allclose(ours.coefficients, reference, atol=1e-5)


def test_cox_standard_errors_match_lifelines(data):
    design = data[COVARIATES].to_numpy(float)
    ours = fit_cox(design, data["time"].to_numpy(), data["cens"].to_numpy(), COVARIATES)

    fitter = CoxPHFitter().fit(data[COVARIATES + ["time", "cens"]], duration_col="time", event_col="cens")
    reference = fitter.standard_errors_[COVARIATES].to_numpy()

    np.testing.assert_allclose(ours.standard_errors, reference, rtol=1e-4)


def test_cox_log_likelihood_matches_lifelines(data):
    design = data[COVARIATES].to_numpy(float)
    ours = fit_cox(design, data["time"].to_numpy(), data["cens"].to_numpy(), COVARIATES)

    fitter = CoxPHFitter().fit(data[COVARIATES + ["time", "cens"]], duration_col="time", event_col="cens")
    assert ours.log_likelihood == pytest.approx(fitter.log_likelihood_, rel=1e-8)


def test_concordance_index_matches_lifelines(data):
    design = data[COVARIATES].to_numpy(float)
    ours = fit_cox(design, data["time"].to_numpy(), data["cens"].to_numpy(), COVARIATES)
    risk = design @ ours.coefficients

    reference = lifelines_concordance(data["time"], -risk, data["cens"])

    # The two implementations differ only in how they credit the 32 pairs of
    # deaths sharing an event time, out of 133,030 comparable pairs. Tie
    # handling in the concordance index is a documented convention rather than
    # a fixed definition, so exact agreement is not expected.
    assert concordance_index(data["time"], data["cens"], risk) == pytest.approx(reference, abs=1e-4)


def test_proportional_hazards_test_matches_lifelines(data):
    """Guards the scaling step. An earlier version correlated raw Schoenfeld
    residuals with time and reported a violation for the treatment variable at
    p < 0.0001, where the correct scaled statistic gives p = 0.82."""
    import warnings

    from lifelines.statistics import proportional_hazard_test

    design = data[COVARIATES].to_numpy(float)
    ours = fit_cox(design, data["time"].to_numpy(), data["cens"].to_numpy(), COVARIATES)
    results = proportional_hazards_test(
        design, data["time"].to_numpy(), data["cens"].to_numpy(), ours.coefficients, COVARIATES
    )

    fitter = CoxPHFitter().fit(data[COVARIATES + ["time", "cens"]], duration_col="time", event_col="cens")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = proportional_hazard_test(fitter, data[COVARIATES + ["time", "cens"]], time_transform="rank")

    for result in results:
        expected = reference.summary.loc[result["covariate"], "p"]
        assert result["p_value"] == pytest.approx(expected, abs=5e-3)
        assert (result["p_value"] < 0.05) == (expected < 0.05)

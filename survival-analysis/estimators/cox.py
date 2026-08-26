from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class CoxFit:
    coefficients: np.ndarray
    standard_errors: np.ndarray
    log_likelihood: float
    iterations: int
    covariates: list[str]

    @property
    def hazard_ratios(self) -> np.ndarray:
        return np.exp(self.coefficients)

    @property
    def z_scores(self) -> np.ndarray:
        return self.coefficients / self.standard_errors

    @property
    def p_values(self) -> np.ndarray:
        return 2 * stats.norm.sf(np.abs(self.z_scores))

    def confidence_intervals(self, level: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
        margin = level * self.standard_errors
        return np.exp(self.coefficients - margin), np.exp(self.coefficients + margin)


def partial_likelihood_terms(design, durations, observed, beta):
    """Efron's approximation for tied event times.

    Ties are not a nuisance detail here: this dataset records survival in whole
    days, so many patients share an event time. Breslow's simpler correction
    biases coefficients toward zero when ties are common, while Efron's
    averages the risk set over the possible orderings within each tie.
    """
    linear_predictor = design @ beta
    weights = np.exp(linear_predictor - linear_predictor.max())

    log_likelihood = 0.0
    gradient = np.zeros(design.shape[1])
    hessian = np.zeros((design.shape[1], design.shape[1]))

    for time in np.unique(durations[observed]):
        tied = (durations == time) & observed
        at_risk = durations >= time
        tie_count = tied.sum()

        risk_weights = weights[at_risk]
        risk_design = design[at_risk]
        tie_weights = weights[tied]
        tie_design = design[tied]

        risk_sum = risk_weights.sum()
        risk_first = risk_weights @ risk_design
        risk_second = (risk_design * risk_weights[:, None]).T @ risk_design

        tie_sum = tie_weights.sum()
        tie_first = tie_weights @ tie_design
        tie_second = (tie_design * tie_weights[:, None]).T @ tie_design

        log_likelihood += (linear_predictor[tied]).sum()
        gradient += tie_design.sum(axis=0)

        for position in range(tie_count):
            share = position / tie_count
            denominator = risk_sum - share * tie_sum
            first = risk_first - share * tie_first
            second = risk_second - share * tie_second

            log_likelihood -= np.log(denominator) + linear_predictor.max()
            mean = first / denominator
            gradient -= mean
            hessian -= second / denominator - np.outer(mean, mean)

    return log_likelihood, gradient, hessian


def fit_cox(design, durations, observed, covariates=None, tolerance=1e-9, max_iterations=50) -> CoxFit:
    """Maximize the Cox partial likelihood by Newton-Raphson.

    The partial likelihood conditions away the baseline hazard entirely, so the
    covariate effects are estimated without ever assuming a shape for it. That
    is the reason the model is used for clinical data, where no parametric
    survival distribution is credible.
    """
    design = np.asarray(design, dtype=float)
    durations = np.asarray(durations, dtype=float)
    observed = np.asarray(observed).astype(bool)

    beta = np.zeros(design.shape[1])
    log_likelihood = -np.inf
    iterations = 0

    for iterations in range(1, max_iterations + 1):
        log_likelihood, gradient, hessian = partial_likelihood_terms(design, durations, observed, beta)
        step = np.linalg.solve(hessian, gradient)
        beta = beta - step
        if np.max(np.abs(step)) < tolerance:
            break

    log_likelihood, _gradient, hessian = partial_likelihood_terms(design, durations, observed, beta)
    covariance = np.linalg.inv(-hessian)

    return CoxFit(
        coefficients=beta,
        standard_errors=np.sqrt(np.diag(covariance)),
        log_likelihood=log_likelihood,
        iterations=iterations,
        covariates=list(covariates) if covariates is not None else [f"x{i}" for i in range(design.shape[1])],
    )


def concordance_index(durations, observed, risk_scores) -> float:
    """Fraction of comparable patient pairs the model ranks correctly.

    A pair is comparable when the earlier event time is an observed death, so
    the true ordering is known. 0.5 is chance.
    """
    durations = np.asarray(durations, float)
    observed = np.asarray(observed).astype(bool)
    risk_scores = np.asarray(risk_scores, float)

    event_indices = np.where(observed)[0]
    concordant = permissible = 0.0

    for i in event_indices:
        later = durations > durations[i]
        concordant += (risk_scores[i] > risk_scores[later]).sum() + 0.5 * (risk_scores[i] == risk_scores[later]).sum()
        permissible += later.sum()

    # Two deaths recorded on the same day are still a comparable pair, but
    # their true ordering is unknown, so neither ranking can be called correct
    # and the pair scores one half. Dropping these instead would quietly
    # change the denominator.
    for position, i in enumerate(event_indices):
        for j in event_indices[position + 1 :]:
            if durations[i] == durations[j]:
                concordant += 0.5
                permissible += 1

    return concordant / permissible if permissible else 0.5

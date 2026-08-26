"""Does hormone therapy extend recurrence-free survival in node-positive
breast cancer, once tumour characteristics are accounted for?"""

from __future__ import annotations

import pathlib

import numpy as np
import matplotlib.pyplot as plt

from estimators.kaplan_meier import (
    kaplan_meier,
    greenwood_standard_error,
    survival_confidence_interval,
    median_survival_time,
)
from estimators.logrank import logrank_test
from estimators.cox import fit_cox, concordance_index
from estimators.diagnostics import proportional_hazards_test
from study_data import load_study_data, COVARIATES, READABLE_NAMES

FIGURES = pathlib.Path(__file__).parent / "figures"


def plot_survival_by_treatment(data):
    figure, axes = plt.subplots(figsize=(8, 5))
    for treated, label, color in [(1.0, "hormone therapy", "#2b6cb0"), (0.0, "no hormone therapy", "#c05621")]:
        group = data[data["horTh_yes"] == treated]
        times, survival, at_risk, deaths = kaplan_meier(group["time"], group["cens"])
        lower, upper = survival_confidence_interval(survival, greenwood_standard_error(survival, at_risk, deaths))

        axes.step(times, survival, where="post", color=color, label=f"{label} (n={len(group)})")
        axes.fill_between(times, lower, upper, step="post", color=color, alpha=0.15)

    axes.set_xlabel("days since surgery")
    axes.set_ylabel("recurrence-free survival")
    axes.set_title("Kaplan-Meier survival with Greenwood confidence bands")
    axes.set_ylim(0, 1)
    axes.legend()
    figure.savefig(FIGURES / "survival_by_treatment.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_hazard_ratios(fit):
    lower, upper = fit.confidence_intervals()
    order = np.argsort(fit.hazard_ratios)
    labels = [READABLE_NAMES[fit.covariates[i]] for i in order]

    figure, axes = plt.subplots(figsize=(8, 4.5))
    positions = np.arange(len(order))
    axes.errorbar(
        fit.hazard_ratios[order], positions,
        xerr=[fit.hazard_ratios[order] - lower[order], upper[order] - fit.hazard_ratios[order]],
        fmt="o", color="#2b6cb0", capsize=3,
    )
    axes.axvline(1.0, color="black", linewidth=0.8, linestyle="--")
    axes.set_yticks(positions)
    axes.set_yticklabels(labels)
    axes.set_xlabel("hazard ratio (95% confidence interval)")
    axes.set_title("Adjusted effect on recurrence risk, Cox proportional hazards")
    figure.savefig(FIGURES / "hazard_ratios.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    data = load_study_data()

    deaths = int(data["cens"].sum())
    print(f"German Breast Cancer Study Group trial 2: {len(data)} patients, {deaths} recurrences "
          f"({deaths / len(data):.0%}), {len(data) - deaths} censored")

    times, survival, _at_risk, _deaths = kaplan_meier(data["time"], data["cens"])
    print(f"Median recurrence-free survival, whole cohort: {median_survival_time(times, survival):.0f} days")

    treated = data[data["horTh_yes"] == 1]
    untreated = data[data["horTh_yes"] == 0]
    for label, group in [("hormone therapy", treated), ("no hormone therapy", untreated)]:
        group_times, group_survival, _a, _d = kaplan_meier(group["time"], group["cens"])
        print(f"  {label} (n={len(group)}): median {median_survival_time(group_times, group_survival):.0f} days")

    statistic, p_value = logrank_test(treated["time"], treated["cens"], untreated["time"], untreated["cens"])
    print(f"\nLog-rank test, unadjusted: chi-squared = {statistic:.3f}, p = {p_value:.4f}")

    design = data[COVARIATES].to_numpy(float)
    fit = fit_cox(design, data["time"].to_numpy(), data["cens"].to_numpy(), COVARIATES)
    lower, upper = fit.confidence_intervals()

    print(f"\nCox proportional hazards, adjusted (converged in {fit.iterations} Newton iterations):")
    print(f"{'covariate':<30}{'hazard ratio':>14}{'95% CI':>22}{'p':>10}")
    for index, name in enumerate(fit.covariates):
        interval = f"[{lower[index]:.3f}, {upper[index]:.3f}]"
        print(f"{READABLE_NAMES[name]:<30}{fit.hazard_ratios[index]:>14.3f}{interval:>22}{fit.p_values[index]:>10.4f}")

    risk = design @ fit.coefficients
    print(f"\nConcordance index: {concordance_index(data['time'], data['cens'], risk):.4f}")

    print("\nProportional hazards assumption (Schoenfeld residuals against ranked time):")
    for result in proportional_hazards_test(design, data["time"].to_numpy(), data["cens"].to_numpy(),
                                            fit.coefficients, COVARIATES):
        verdict = "violated" if result["p_value"] < 0.05 else "holds"
        print(f"  {READABLE_NAMES[result['covariate']]:<30}"
              f"chi-squared = {result['test_statistic']:>7.3f}  p = {result['p_value']:.4f}  {verdict}")

    plot_survival_by_treatment(data)
    plot_hazard_ratios(fit)


if __name__ == "__main__":
    main()

import pathlib

import numpy as np
import matplotlib.pyplot as plt

from src.boarding_school_data import POPULATION, INITIAL_INFECTED, DAYS, IN_BED
from src.fitting import fit_sir, r_squared
from src.sir_model import simulate_sir, basic_reproduction_number, final_size_relation

RESULTS_DIR = pathlib.Path(__file__).parent.parent / "results"


def plot_fit(t_fine, s_fine, i_fine, r_fine):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t_fine, s_fine, label="Susceptible", color="#2b6cb0")
    ax.plot(t_fine, i_fine, label="Infected", color="#c05621")
    ax.plot(t_fine, r_fine, label="Recovered", color="#2f855a")
    ax.scatter(DAYS, IN_BED, color="black", zorder=5, label="Observed (in bed)")
    ax.set_xlabel("Day")
    ax.set_ylabel("Boys")
    ax.set_title("SIR fit to the 1978 boarding school influenza outbreak")
    ax.legend()
    fig.savefig(RESULTS_DIR / "sir_fit.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    (beta, gamma), errors = fit_sir(DAYS, IN_BED, POPULATION, INITIAL_INFECTED)
    r0 = basic_reproduction_number(beta, gamma)

    t_fine = np.linspace(0, 14, 200)
    s_fine, i_fine, r_fine = simulate_sir(beta, gamma, POPULATION, INITIAL_INFECTED, t_fine)
    plot_fit(t_fine, s_fine, i_fine, r_fine)

    _s_days, i_days, _r_days = simulate_sir(beta, gamma, POPULATION, INITIAL_INFECTED, DAYS)
    fit_quality = r_squared(IN_BED, i_days)

    predicted_attack_rate = final_size_relation(r0)

    print(f"Fitted transmission rate beta = {beta:.3f} +/- {errors[0]:.3f} per day")
    print(f"Fitted recovery rate gamma = {gamma:.3f} +/- {errors[1]:.3f} per day")
    print(f"Basic reproduction number R0 = {r0:.2f}")
    print(f"Goodness of fit: R-squared = {fit_quality:.4f}")
    print(f"Analytic final attack rate (Kermack-McKendrick 1927): {predicted_attack_rate:.1%} of {POPULATION} boys")


if __name__ == "__main__":
    main()

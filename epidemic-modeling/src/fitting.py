import numpy as np
from scipy.optimize import curve_fit

from src.sir_model import simulate_sir


def fit_sir(t_data, infected_data, population, initial_infected):
    def model(t, beta, gamma):
        _s, i, _r = simulate_sir(beta, gamma, population, initial_infected, t)
        return i

    popt, pcov = curve_fit(model, t_data, infected_data, p0=[0.5, 0.3], bounds=(0, 5))
    errors = np.sqrt(np.diag(pcov))
    return popt, errors


def r_squared(observed, predicted) -> float:
    residual_sum_of_squares = np.sum((observed - predicted) ** 2)
    total_sum_of_squares = np.sum((observed - np.mean(observed)) ** 2)
    return 1 - residual_sum_of_squares / total_sum_of_squares

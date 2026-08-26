import numpy as np
import pytest

from src.sir_model import simulate_sir, basic_reproduction_number, final_size_relation


def test_population_is_conserved():
    t = np.linspace(0, 30, 60)
    s, i, r = simulate_sir(beta=1.0, gamma=0.4, population=1000, initial_infected=5, t_eval=t)
    total = s + i + r
    assert total == pytest.approx(1000, abs=1e-4)


def test_no_epidemic_below_threshold():
    t = np.linspace(0, 60, 60)
    s, i, r = simulate_sir(beta=0.2, gamma=0.5, population=1000, initial_infected=5, t_eval=t)
    assert i.max() <= 5


def test_r0_formula():
    assert basic_reproduction_number(beta=2.0, gamma=0.5) == pytest.approx(4.0)


def test_final_size_relation_matches_long_time_ode_integration():
    """Kermack & McKendrick 1927 analytic final size vs direct ODE integration."""
    beta, gamma, population = 1.0, 0.4, 10000
    t = np.linspace(0, 500, 2000)
    s, _i, _r = simulate_sir(beta, gamma, population, initial_infected=5, t_eval=t)
    r0 = basic_reproduction_number(beta, gamma)
    analytic_final_susceptible_fraction = 1 - final_size_relation(r0)
    numeric_final_susceptible_fraction = s[-1] / population
    assert analytic_final_susceptible_fraction == pytest.approx(numeric_final_susceptible_fraction, abs=1e-3)

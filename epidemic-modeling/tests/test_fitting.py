import numpy as np
import pytest

from src.sir_model import simulate_sir
from src.fitting import fit_sir, r_squared
from src.boarding_school_data import POPULATION, INITIAL_INFECTED, DAYS, IN_BED


def test_fit_recovers_known_synthetic_parameters():
    true_beta, true_gamma = 0.8, 0.3
    t = np.arange(1, 20)
    _s, i, _r = simulate_sir(true_beta, true_gamma, 1000, 2, t)
    (beta, gamma), _errors = fit_sir(t, i, 1000, 2)
    assert beta == pytest.approx(true_beta, rel=1e-2)
    assert gamma == pytest.approx(true_gamma, rel=1e-2)


def test_fit_on_real_boarding_school_outbreak_is_a_good_fit():
    """British Medical Journal 1978, 1(6112), p. 587."""
    (beta, gamma), _errors = fit_sir(DAYS, IN_BED, POPULATION, INITIAL_INFECTED)
    _s, i, _r = simulate_sir(beta, gamma, POPULATION, INITIAL_INFECTED, DAYS)
    assert r_squared(IN_BED, i) > 0.9
    r0 = beta / gamma
    assert 2.0 < r0 < 6.0

import numpy as np
from scipy.integrate import solve_ivp


def sir_derivatives(t, state, beta, gamma, population):
    s, i, r = state
    infection = beta * s * i / population
    recovery = gamma * i
    return [-infection, infection - recovery, recovery]


def simulate_sir(beta, gamma, population, initial_infected, t_eval):
    initial_state = [population - initial_infected, initial_infected, 0]
    solution = solve_ivp(
        sir_derivatives,
        t_span=(t_eval[0], t_eval[-1]),
        y0=initial_state,
        args=(beta, gamma, population),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-8,
    )
    return solution.y[0], solution.y[1], solution.y[2]


def basic_reproduction_number(beta, gamma) -> float:
    return beta / gamma


def final_size_relation(r0: float) -> float:
    """Fraction ultimately infected, solving 1 - s_inf = 1 - exp(-r0 * (1 - s_inf))
    (Kermack & McKendrick, Proc. R. Soc. A 115, 700-721, 1927)."""
    s_inf = 0.5
    for _ in range(200):
        s_inf = np.exp(-r0 * (1 - s_inf))
    return 1 - s_inf

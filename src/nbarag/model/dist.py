"""Negative binomial outcome distribution and betting-price maths."""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import nbinom

ALPHA_MIN, ALPHA_MAX = 1e-3, 3.0


def alpha_of(theta: np.ndarray, mu: np.ndarray, cv: np.ndarray) -> np.ndarray:
    """Overdispersion (var = mu + alpha * mu^2) from the mean and the minutes uncertainty."""
    raw = theta[0] + theta[1] * np.log(mu) + theta[2] * np.log(cv)
    return np.exp(np.clip(raw, np.log(ALPHA_MIN), np.log(ALPHA_MAX)))


def _params(mu, alpha):
    n = 1.0 / alpha
    return n, n / (n + mu)


def fit_dispersion(y, mu, cv, max_rows: int = 20_000) -> np.ndarray:
    """Maximum likelihood on out-of-sample predictions, most recent rows first."""
    y, mu, cv = (np.asarray(a, float)[-max_rows:] for a in (y, mu, cv))

    def nll(theta):
        return -nbinom.logpmf(y, *_params(mu, alpha_of(theta, mu, cv))).mean()

    return minimize(nll, np.array([-2.0, 0.0, 0.0]), method="Nelder-Mead",
                    options={"maxiter": 400, "xatol": 1e-3, "fatol": 1e-5}).x


def prob_over(mu, alpha, line) -> np.ndarray:
    """P(over | no push), so whole-number lines are handled like the bookmaker settles them."""
    n, p = _params(np.asarray(mu, float), np.asarray(alpha, float))
    line = np.asarray(line, float)
    over = nbinom.sf(np.floor(line), n, p)
    under = nbinom.cdf(np.ceil(line) - 1, n, p)
    return over / (over + under)


def devig(over_price, under_price) -> np.ndarray:
    """Bookmaker's fair over probability: margin removed in proportion."""
    a, b = 1 / np.asarray(over_price, float), 1 / np.asarray(under_price, float)
    return a / (a + b)

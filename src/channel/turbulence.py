from __future__ import annotations

import numpy as np


def gamma_gamma_params(cn2: float, wavelength_m: float, distance_m: float) -> tuple[float, float]:
    k = 2 * np.pi / wavelength_m
    sigma_r2 = 1.23 * cn2 * (k ** (7 / 6)) * (distance_m ** (11 / 6))
    alpha = (np.exp(0.49 * sigma_r2 / ((1 + 1.11 * sigma_r2 ** (12 / 5)) ** (7 / 6))) - 1) ** -1
    beta = (np.exp(0.51 * sigma_r2 / ((1 + 0.69 * sigma_r2 ** (12 / 5)) ** (5 / 6))) - 1) ** -1
    return float(alpha), float(beta)


def sample_gamma_gamma(size: int, alpha: float, beta: float, rng: np.random.Generator) -> np.ndarray:
    x = rng.gamma(shape=alpha, scale=1 / alpha, size=size)
    y = rng.gamma(shape=beta, scale=1 / beta, size=size)
    return x * y


def gamma_gamma_pdf(i: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    # Optional dependency: only needed for plotting/analysis, not for the main simulation loop.
    from scipy.special import gamma, kv  # type: ignore

    i = np.asarray(i)
    c = 2 * (alpha * beta) ** ((alpha + beta) / 2) / (gamma(alpha) * gamma(beta))
    nu = alpha - beta
    return c * (i ** ((alpha + beta) / 2 - 1)) * kv(nu, 2 * np.sqrt(alpha * beta * i))


if __name__ == "__main__":
    rng = np.random.default_rng(9)
    a, b = gamma_gamma_params(cn2=1e-14, wavelength_m=1550e-9, distance_m=1000.0)
    s = sample_gamma_gamma(size=10000, alpha=a, beta=b, rng=rng)
    print(f"alpha={a:.3f}, beta={b:.3f}, E[I]={np.mean(s):.3f}, Var[I]={np.var(s):.3f}")

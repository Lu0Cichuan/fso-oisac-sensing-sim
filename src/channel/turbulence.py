from __future__ import annotations

import numpy as np


# Spherical-wave Rytov variance is the default because realistic FSO links
# use finite-aperture transmitters (Gaussian beam approximating spherical wave),
# not the infinite plane-wave idealization.  The plane-wave case is retained
# for backward compatibility and cross-validation with plane-wave literature.


def sigma_r2(
    cn2: float,
    wavelength_m: float,
    distance_m: float,
    wave_type: str = "spherical",
) -> float:
    """Rytov variance (scintillation strength metric).

    Args:
        cn2: Refractive index structure constant.
        wavelength_m: Optical wavelength (m).
        distance_m: Link distance (m).
        wave_type: ``"spherical"`` (default, coefficient 0.5) or
            ``"plane"`` (coefficient 1.23, backward-compatible old behaviour).

    Returns:
        σ_R² — dimensionless Rytov variance.

    Note:
        The spherical-wave coefficient (0.5) is the physics-appropriate choice
        for finite-aperture FSO transmitters.  Plane-wave (1.23) is retained
        for literature cross-validation.
    """
    k = 2 * np.pi / wavelength_m
    coeff = 0.5 if wave_type == "spherical" else 1.23
    return float(coeff * cn2 * (k ** (7 / 6)) * (distance_m ** (11 / 6)))


def gamma_gamma_params(
    cn2: float, wavelength_m: float, distance_m: float, wave_type: str = "spherical",
) -> tuple[float, float]:
    sr2 = sigma_r2(cn2, wavelength_m, distance_m, wave_type=wave_type)
    alpha = (np.exp(0.49 * sr2 / ((1 + 1.11 * sr2 ** (12 / 5)) ** (7 / 6))) - 1) ** -1
    beta = (np.exp(0.51 * sr2 / ((1 + 0.69 * sr2 ** (12 / 5)) ** (5 / 6))) - 1) ** -1
    return float(alpha), float(beta)


def sample_gamma_gamma(size: int, alpha: float, beta: float, rng: np.random.Generator) -> np.ndarray:
    x = rng.gamma(shape=alpha, scale=1 / alpha, size=size)
    y = rng.gamma(shape=beta, scale=1 / beta, size=size)
    return x * y


def gamma_gamma_pdf(i: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    # Optional dependency: only needed for plotting/analysis, not for the main simulation loop.
    from scipy.special import gammaln, kv  # type: ignore

    i = np.asarray(i, dtype=float)
    eps = 1e-300
    i_safe = np.maximum(i, eps)

    ab = alpha * beta
    asum = alpha + beta
    nu = alpha - beta

    # Log-space computation avoids gamma(alpha > 80) overflow.
    log_c = np.log(2.0) + (asum / 2.0) * np.log(ab) - gammaln(alpha) - gammaln(beta)
    log_power = (asum / 2.0 - 1.0) * np.log(i_safe)
    y = 2.0 * np.sqrt(ab * i_safe)
    kv_vals = kv(nu, y)
    kv_safe = np.maximum(kv_vals, eps)
    log_kv = np.log(kv_safe)

    log_pdf = log_c + log_power + log_kv
    log_pdf = np.clip(log_pdf, -700.0, 700.0)
    return np.exp(log_pdf).astype(np.float64)


if __name__ == "__main__":
    rng = np.random.default_rng(9)
    a, b = gamma_gamma_params(cn2=1e-14, wavelength_m=1550e-9, distance_m=1000.0)
    s = sample_gamma_gamma(size=10000, alpha=a, beta=b, rng=rng)
    print(f"alpha={a:.3f}, beta={b:.3f}, E[I]={np.mean(s):.3f}, Var[I]={np.var(s):.3f}")

    # Verify log-safe PDF with large shape parameters (alpha > 80).
    i_test = np.linspace(0.01, 3.0, 100)
    pdf_val = gamma_gamma_pdf(i_test, alpha=200.0, beta=200.0)
    print(f"gamma_gamma_pdf(alpha=200, beta=200) — max={pdf_val.max():.4e}, sum={pdf_val.sum() * (i_test[1] - i_test[0]):.4f}")

from __future__ import annotations

import numpy as np

from src.channel.turbulence import gamma_gamma_params


def scintillation_index(intensity: np.ndarray) -> float:
    m = np.mean(intensity)
    v = np.var(intensity)
    return float(v / (m**2 + 1e-15))


def estimate_tof_distance_m(delay_samples: int, fs_hz: float, c: float) -> float:
    tof = delay_samples / fs_hz
    return float(c * tof / 2.0)


def estimate_attenuation_coeff(rx_power: np.ndarray, tx_power: np.ndarray, distance_km: float) -> float:
    ratio = np.clip(np.mean(rx_power) / (np.mean(tx_power) + 1e-15), 1e-12, None)
    # In finite-sample turbulence, ratio can exceed 1 momentarily; attenuation is non-negative.
    coeff = -np.log(ratio) / max(distance_km, 1e-12)
    return float(max(coeff, 0.0))


def theoretical_scintillation_index(alpha: float, beta: float) -> float:
    return float(1.0 / alpha + 1.0 / beta + 1.0 / (alpha * beta))


def estimate_cn2_from_scintillation(
    sigma_i2_measured: float,
    wavelength_m: float,
    distance_m: float,
    cn2_grid: np.ndarray | None = None,
) -> float:
    if cn2_grid is None:
        cn2_grid = np.logspace(-17, -12, 400)
    errs = []
    for cn2 in cn2_grid:
        alpha, beta = gamma_gamma_params(cn2=float(cn2), wavelength_m=wavelength_m, distance_m=distance_m)
        sigma_pred = theoretical_scintillation_index(alpha, beta)
        errs.append(abs(sigma_pred - sigma_i2_measured))
    best_idx = int(np.argmin(errs))
    return float(cn2_grid[best_idx])


if __name__ == "__main__":
    rng = np.random.default_rng(17)
    i = np.abs(1 + 0.3 * rng.normal(size=1000))
    print("Scintillation index:", scintillation_index(i))
    print("Distance (sample delay 80):", estimate_tof_distance_m(80, fs_hz=1e9, c=3e8))

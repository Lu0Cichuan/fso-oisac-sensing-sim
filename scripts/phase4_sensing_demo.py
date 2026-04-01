from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.settings import build_default_config
from src.channel.fso_channel import beers_lambert_gain
from src.channel.turbulence import gamma_gamma_params, sample_gamma_gamma
from src.sensing.estimators import (
    estimate_attenuation_coeff,
    estimate_tof_distance_m,
    scintillation_index,
)


def main() -> None:
    cfg = build_default_config()
    rng = np.random.default_rng(cfg.rng_seed)

    alpha, beta = gamma_gamma_params(cfg.cn2, cfg.constants.wavelength_m, cfg.distance_m)
    turb = sample_gamma_gamma(size=80_000, alpha=alpha, beta=beta, rng=rng)
    atten = beers_lambert_gain(cfg.distance_m, cfg.visibility_km, cfg.constants.wavelength_m)
    tx = np.full_like(turb, fill_value=cfg.tx_power_w)
    rx = tx * turb * atten

    si = scintillation_index(rx)
    alpha_hat = estimate_attenuation_coeff(rx_power=rx, tx_power=tx, distance_km=cfg.distance_m / 1000.0)
    delay_samples = int(round((2 * cfg.distance_m / cfg.constants.c) * cfg.fs_hz))
    dist_hat = estimate_tof_distance_m(delay_samples=delay_samples, fs_hz=cfg.fs_hz, c=cfg.constants.c)

    print(f"Phase 4 sensing demo")
    print(f"Scintillation index sigma_I^2={si:.4f}")
    print(f"Estimated attenuation coeff={alpha_hat:.4f} km^-1")
    print(f"ToF delay samples={delay_samples}, estimated distance={dist_hat:.3f} m")


if __name__ == "__main__":
    main()

from __future__ import annotations

import numpy as np


def add_awgn(
    signal: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    *,
    ref_power: float | None = None,
) -> np.ndarray:
    """
    Add complex/real AWGN with a target SNR.

    Notes:
        - If ref_power is None (default), noise power is derived from the current signal power.
          This keeps the *post-attenuation* SNR approximately constant.
        - If ref_power is provided, noise power is derived from that reference instead, which
          makes SNR degrade when the signal is attenuated (more physically realistic for a
          receiver-noise-limited link budget).
    """
    power = float(np.mean(np.abs(signal) ** 2)) if ref_power is None else float(ref_power)
    snr_lin = 10 ** (snr_db / 10.0)
    noise_power = power / snr_lin
    if np.iscomplexobj(signal):
        noise = (rng.normal(size=signal.shape) + 1j * rng.normal(size=signal.shape)) * np.sqrt(
            noise_power / 2
        )
    else:
        noise = rng.normal(size=signal.shape) * np.sqrt(noise_power)
    return signal + noise


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    x = np.ones(16, dtype=complex)
    y = add_awgn(x, snr_db=10.0, rng=rng)
    print("Noisy power:", np.mean(np.abs(y) ** 2))

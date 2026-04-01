from __future__ import annotations

import numpy as np

from configs.settings import PhysicalConstants
from src.channel.awgn import add_awgn
from src.channel.turbulence import gamma_gamma_params, sample_gamma_gamma


def beers_lambert_gain(distance_m: float, visibility_km: float, wavelength_m: float) -> float:
    """
    Path attenuation (power gain) via Beer–Lambert / Kim visibility model.

    Args:
        distance_m: Link distance (m).
        visibility_km: Meteorological visibility (km). Must be > 0.
        wavelength_m: Optical wavelength (m).

    Returns:
        Power gain in (0, 1].
    """
    if visibility_km <= 0:
        raise ValueError("visibility_km must be > 0.")
    distance_km = distance_m / 1000.0
    q = 1.6  # Kim model mid-visibility coefficient
    extinction_coeff_km = 3.91 / visibility_km * (wavelength_m / 550e-9) ** (-q)
    return float(np.exp(-extinction_coeff_km * distance_km))


def add_optical_receiver_noise(
    signal_w: np.ndarray,
    constants: PhysicalConstants,
    bandwidth_hz: float,
    load_res_ohm: float,
    responsivity_a_per_w: float,
    rng: np.random.Generator,
) -> np.ndarray:
    current_a = responsivity_a_per_w * signal_w
    shot_var = 2 * constants.q_e * np.abs(current_a) * bandwidth_hz
    thermal_var = 4 * constants.k_b * constants.temperature_k * bandwidth_hz / load_res_ohm
    noise = rng.normal(scale=np.sqrt(shot_var + thermal_var), size=signal_w.shape)
    return signal_w + noise / max(responsivity_a_per_w, 1e-12)


def apply_fso_channel(
    tx_waveform: np.ndarray,
    distance_m: float,
    visibility_km: float,
    cn2: float,
    wavelength_m: float,
    rng: np.random.Generator,
    snr_db: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply a simplified FSO channel model to a (baseband) waveform.

    Model components:
        - Gamma-Gamma turbulence fading (multiplicative, per-sample)
        - Beer–Lambert attenuation (multiplicative, constant over the frame)
        - AWGN (additive, controlled by snr_db)

    Returns:
        (rx_waveform, turbulence_gain)
    """
    alpha, beta = gamma_gamma_params(cn2=cn2, wavelength_m=wavelength_m, distance_m=distance_m)
    turb = sample_gamma_gamma(size=tx_waveform.size, alpha=alpha, beta=beta, rng=rng)
    atten = beers_lambert_gain(distance_m=distance_m, visibility_km=visibility_km, wavelength_m=wavelength_m)
    rx = tx_waveform * turb * atten
    # Use pre-channel reference power for AWGN so attenuation reduces post-channel SNR.
    ref_power = float(np.mean(np.abs(tx_waveform) ** 2))
    rx = add_awgn(rx, snr_db=snr_db, rng=rng, ref_power=ref_power)
    return rx, turb


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    x = np.ones(1024)
    y, g = apply_fso_channel(
        tx_waveform=x,
        distance_m=1000.0,
        visibility_km=5.0,
        cn2=1e-14,
        wavelength_m=1550e-9,
        rng=rng,
        snr_db=20.0,
    )
    print("Channel gain mean:", float(np.mean(g)))
    print("Received mean:", float(np.mean(y)))

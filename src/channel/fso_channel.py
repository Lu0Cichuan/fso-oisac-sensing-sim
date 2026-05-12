from __future__ import annotations

import numpy as np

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
    if visibility_km > 50:
        q = 1.6
    elif visibility_km > 6:
        q = 1.3
    elif visibility_km > 1:
        q = 0.16 * visibility_km + 0.34
    elif visibility_km > 0.5:
        q = visibility_km - 0.5
    else:
        q = 0.0
    extinction_coeff_km = 3.91 / visibility_km * (wavelength_m / 550e-9) ** (-q)
    return float(np.exp(-extinction_coeff_km * distance_km))


def apply_fso_channel(
    tx_waveform: np.ndarray,
    distance_m: float,
    visibility_km: float,
    cn2: float,
    wavelength_m: float,
    rng: np.random.Generator,
    snr_db: float,
    geometric_gain: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply a simplified FSO channel model to a (baseband) waveform.

    Model components:
        - Gamma-Gamma turbulence fading (intensity I ~ GG, applied as sqrt(I) to field amplitude)
        - Beer–Lambert attenuation (power gain, applied as sqrt(G) to field amplitude)
        - Geometric coupling loss (power gain, applied as sqrt(eta_geom) to field amplitude)
        - AWGN (additive, noise power referenced to tx_power: receiver-noise-limited link)

    Signal domain (all in SI base units):
        s[n]  = complex baseband field amplitude
        turb  = I[n] ~ Gamma-Gamma(alpha, beta),  E[I]=1  (intensity)
        atten = exp(-beta_ext * L) * eta_geom  (total power gain, dimensionless)
        rx[n] = s[n] * sqrt(I[n] * atten) + noise[n]
        noise_power = tx_power / snr_linear

    Args:
        geometric_gain: Geometric coupling efficiency eta_geom in (0, 1].
            Fraction of TX power captured by RX aperture.
            Default 1.0 for backward compatibility (perfect collimation).
            Realistic values: 0.005–0.70 depending on beam divergence and tracking.
            Working default in settings.py: 0.20 (moderate beam, basic tracking, ~−7 dB).

    Returns:
        (rx_waveform, turbulence_intensity)
        - rx_waveform: complex baseband field after channel + AWGN
        - turbulence_intensity: I[n] array (intensity, mean~1.0) for scintillation analysis
    """
    if distance_m <= 0 or cn2 <= 0 or wavelength_m <= 0:
        raise ValueError(
            f"distance_m, cn2, and wavelength_m must be positive "
            f"(got distance_m={distance_m}, cn2={cn2}, wavelength_m={wavelength_m})"
        )
    alpha, beta = gamma_gamma_params(cn2=cn2, wavelength_m=wavelength_m, distance_m=distance_m)
    turb = sample_gamma_gamma(size=tx_waveform.size, alpha=alpha, beta=beta, rng=rng)
    atten = beers_lambert_gain(distance_m=distance_m, visibility_km=visibility_km, wavelength_m=wavelength_m) * geometric_gain
    # Field amplitude gain: sqrt(intensity * power_gain) = sqrt(I * G)
    # Both turb (I ~ Gamma-Gamma) and atten (G ~ Beer-Lambert) are intensity/power-domain;
    # the waveform is field-domain, so we take sqrt for correct physical scaling.
    amplitude_gain = np.sqrt(turb * atten)
    rx = tx_waveform * amplitude_gain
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

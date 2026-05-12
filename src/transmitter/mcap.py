from __future__ import annotations

import numpy as np


def srrc_pulse(alpha: float, sps: int, span_symbols: int) -> np.ndarray:
    n = np.arange(-span_symbols * sps, span_symbols * sps + 1, dtype=float)
    t = n / sps
    eps = 1e-12
    # General formula (vectorized for all t)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = np.sin(np.pi * t * (1 - alpha)) + 4 * alpha * t * np.cos(
            np.pi * t * (1 + alpha)
        )
        den = np.pi * t * (1 - (4 * alpha * t) ** 2)
        h = num / den
    # Edge case: |4*alpha*t| ≈ 1 → denominator ~ 0, use limit formula
    mask_edge = np.abs(np.abs(4 * alpha * t) - 1.0) < 1e-8
    h[mask_edge] = (alpha / np.sqrt(2)) * (
        (1 + 2 / np.pi) * np.sin(np.pi / (4 * alpha))
        + (1 - 2 / np.pi) * np.cos(np.pi / (4 * alpha))
    )
    # Zero case: t ≈ 0 → use L'Hôpital limit
    mask_zero = np.abs(t) < eps
    h[mask_zero] = 1.0 - alpha + 4 * alpha / np.pi
    h /= np.sqrt(np.sum(h**2))
    return h


def upsample(x: np.ndarray, sps: int) -> np.ndarray:
    y = np.zeros(len(x) * sps, dtype=complex)
    y[::sps] = x
    return y


def mcap_modulate_subbands(
    chips: np.ndarray,
    num_subbands: int,
    sps: int,
    alpha: float,
    span_symbols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Map chip stream into m-CAP subbands and sum to real waveform.

    理论依据:
        为避免 4 子带在离散频域发生明显重叠，每个子带的有效符号速率应降低到原来的 1/num_subbands。
        这里通过在每个子带上采用 sps*num_subbands 的上采样倍数，实现频谱压缩后再进行频分复用。
    """
    samples_per_chip_subband = int(sps * num_subbands)
    h = srrc_pulse(alpha=alpha, sps=samples_per_chip_subband, span_symbols=span_symbols)
    chunks = np.array_split(chips, num_subbands)
    max_len = max(len(c) for c in chunks)
    padded = [np.pad(c, (0, max_len - len(c))) for c in chunks]
    mat = np.stack(padded, axis=0)

    band_waveforms = []
    n = np.arange(max_len * samples_per_chip_subband)
    for k in range(num_subbands):
        u = upsample(mat[k], sps=samples_per_chip_subband)
        bb = np.convolve(u, h, mode="same")
        fc = (k + 0.5) / (2 * num_subbands)  # normalized to Fs
        carrier_i = np.cos(2 * np.pi * fc * n)
        carrier_q = -np.sin(2 * np.pi * fc * n)
        wf = bb.real * carrier_i + bb.imag * carrier_q
        band_waveforms.append(wf)
    bands = np.stack(band_waveforms, axis=0)
    tx = np.sum(bands, axis=0)
    return tx.astype(float), bands


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    chips = (rng.choice([-1, 1], size=128) + 1j * rng.choice([-1, 1], size=128)) / np.sqrt(2)
    tx, bands = mcap_modulate_subbands(chips, num_subbands=4, sps=4, alpha=0.2, span_symbols=8)
    print("Composite shape:", tx.shape)
    print("Bands shape:", bands.shape)

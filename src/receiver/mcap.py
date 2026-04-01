from __future__ import annotations

import numpy as np

from src.transmitter.mcap import srrc_pulse


def mcap_demodulate_to_chips(
    rx_waveform: np.ndarray,
    total_chips: int,
    num_subbands: int,
    sps: int,
    alpha: float,
    span_symbols: int,
    timing_phase: int = 0,
) -> np.ndarray:
    """
    Recover complex DSSS chips from real-valued m-CAP composite waveform.

    理论依据:
        与发射端一致，接收端每子带使用 sps*num_subbands 的采样间隔进行匹配滤波与抽样，
        从而匹配压缩后的子带带宽，降低子带重叠引起的串扰。
    """
    max_len = int(np.ceil(total_chips / num_subbands))
    samples_per_chip_subband = int(sps * num_subbands)
    # Make sure downsampling starting at `timing_phase` still yields >= max_len samples.
    n = np.arange((max_len + 1) * samples_per_chip_subband)
    rx = rx_waveform[: n.size]
    if rx.size < n.size:
        rx = np.pad(rx, (0, n.size - rx.size))

    h = srrc_pulse(alpha=alpha, sps=samples_per_chip_subband, span_symbols=span_symbols)
    rec_bands = []
    for k in range(num_subbands):
        fc = (k + 0.5) / (2 * num_subbands)
        carrier_i = np.cos(2 * np.pi * fc * n)
        carrier_q = -np.sin(2 * np.pi * fc * n)
        # 2x compensates image split after mixing.
        i_bb = np.convolve(2.0 * rx * carrier_i, h, mode="same")
        q_bb = np.convolve(2.0 * rx * carrier_q, h, mode="same")
        chips = i_bb[timing_phase::samples_per_chip_subband] + 1j * q_bb[timing_phase::samples_per_chip_subband]
        rec_bands.append(chips[:max_len])

    # Undo the same array_split mapping as transmitter.
    lengths = [len(x) for x in np.array_split(np.arange(total_chips), num_subbands)]
    recovered = []
    for band, ln in zip(rec_bands, lengths):
        recovered.append(band[:ln])
    return np.concatenate(recovered)


if __name__ == "__main__":
    rng = np.random.default_rng(23)
    chips = (rng.choice([-1, 1], size=400) + 1j * rng.choice([-1, 1], size=400)) / np.sqrt(2)
    from src.transmitter.mcap import mcap_modulate_subbands

    tx, _ = mcap_modulate_subbands(chips, num_subbands=4, sps=4, alpha=0.2, span_symbols=8)
    rec = mcap_demodulate_to_chips(
        rx_waveform=tx,
        total_chips=chips.size,
        num_subbands=4,
        sps=4,
        alpha=0.2,
        span_symbols=8,
    )
    nmse = np.mean(np.abs(chips - rec[: chips.size]) ** 2) / (np.mean(np.abs(chips) ** 2) + 1e-15)
    print("m-CAP demod NMSE:", float(nmse))

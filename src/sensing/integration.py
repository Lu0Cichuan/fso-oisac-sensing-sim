from __future__ import annotations

import numpy as np

from src.channel.fso_channel import apply_fso_channel
from src.receiver.demod import dsss_despread, qpsk_hard_demod
from src.receiver.sync_equalize import (
    extract_and_equalize_data_chips,
    sync_and_equalize_mcap_dsss,
)
from src.sensing.estimators import (
    estimate_attenuation_coeff,
    estimate_cn2_dual_moment,
    estimate_tof_jitter_from_correlation,
    scintillation_index,
    select_sf_from_cn2,
)
from src.transmitter.dsss import bits_to_qpsk, dsss_spread, generate_m_sequence, generate_m_sequence_by_sf
from src.transmitter.mcap import mcap_modulate_subbands

# SF → QPSK symbol encoding for the last 2 preamble symbols.
# Repetition coding: both symbols use the same constellation for robustness.
_SF_ENCODE_MAP: dict[int, tuple[complex, complex]] = {
    1: (1 + 1j, 1 + 1j),
    3: (-1 - 1j, -1 - 1j),
    7: (1 + 1j, -1 - 1j),
    15: (-1 + 1j, 1 - 1j),
    31: (1 - 1j, -1 + 1j),
}
_SF_DECODE_TABLE: list[tuple[int, list[complex]]] = [
    (sf, [s / np.sqrt(2.0), s2 / np.sqrt(2.0)])
    for sf, (s, s2) in _SF_ENCODE_MAP.items()
]


def _encode_sf_to_symbols(sf: int) -> np.ndarray:
    """Encode SF choice into 2 QPSK preamble symbols (repetition coded)."""
    if sf not in _SF_ENCODE_MAP:
        raise ValueError(f"Unsupported SF={sf} for preamble encoding.")
    s1, s2 = _SF_ENCODE_MAP[sf]
    return np.array([s1 / np.sqrt(2.0), s2 / np.sqrt(2.0)], dtype=complex)


def _decode_sf_from_symbols(symbols: np.ndarray) -> int:
    """Decode SF from 2 received QPSK preamble symbols (minimum distance)."""
    if symbols.size < 2:
        return 31  # fallback to default
    rx = np.asarray(symbols[:2], dtype=complex)
    best_sf = 31
    best_dist = float("inf")
    for sf, template in _SF_DECODE_TABLE:
        d = float(np.sum(np.abs(rx - np.array(template)) ** 2))
        if d < best_dist:
            best_dist = d
            best_sf = sf
    return best_sf


# Ring buffer for multi-frame correlation peak accumulation (dual-moment estimation).
_PEAK_BUFFER: list[int] = []
_PEAK_BUFFER_MAXLEN: int = 20


def _add_peak(peak: int) -> None:
    """Store a correlation peak index and enforce the ring-buffer limit."""
    _PEAK_BUFFER.append(peak)
    if len(_PEAK_BUFFER) > _PEAK_BUFFER_MAXLEN:
        _PEAK_BUFFER.pop(0)


def get_peak_buffer() -> list[int]:
    """Return a copy of the current peak buffer."""
    return list(_PEAK_BUFFER)


def reset_peak_buffer() -> None:
    """Clear the peak ring buffer."""
    _PEAK_BUFFER.clear()


def _generate_data_pn(sf: int) -> np.ndarray:
    """Generate proper M-sequence PN for the selected data SF."""
    return generate_m_sequence_by_sf(sf).astype(np.int8)


def run_once(
    snr_db: float,
    seed: int | None = None,
    bits_per_frame: int | None = None,
    cfg=None,
    *,
    data_sf: int | None = None,
    return_cn2: bool = False,
) -> tuple[float, float, float] | tuple[float, float, float, float]:
    """
    Run one full m-CAP + DSSS + FSO frame with Cn2 sensing diagnostics.

    Supports adaptive spreading factor (SF): when ``cfg.adaptive_sf_enabled`` is
    True and ``data_sf`` is None, the data SF is automatically selected based on
    the turbulence strength (σ_R² computed from ``cfg.cn2``).  The preamble
    always uses ``cfg.preamble_sf`` (default 31) for reliable sync.

    Args:
        snr_db: Signal-to-noise ratio (dB).
        seed: Random seed (defaults to cfg.rng_seed).
        bits_per_frame: Override for bits per frame.
        cfg: SystemConfig instance (caller's config; lazy-built if None).
        data_sf: Override data spreading factor.  If None and
                 ``cfg.adaptive_sf_enabled`` is True, auto-selects from Cn2.

    Returns:
        (ber, scintillation_index, attenuation_coeff_est)
    """
    if cfg is None:
        from configs.settings import build_default_config

        cfg = build_default_config()
    if bits_per_frame is not None:
        cfg.bits_per_frame = int(bits_per_frame)
    cfg._auto_derive_sampling()
    if cfg.dual_moment_enabled:
        reset_peak_buffer()
    rng = np.random.default_rng(cfg.rng_seed if seed is None else seed)

    # --- SF selection ---
    preamble_sf = int(cfg.preamble_sf)
    if data_sf is not None:
        sf_data = int(data_sf)
    elif cfg.adaptive_sf_enabled:
        sf_data = select_sf_from_cn2(
            cn2=cfg.cn2,
            wavelength_m=cfg.constants.wavelength_m,
            distance_m=cfg.distance_m,
            table=cfg.sf_selection_table,
        )
    else:
        sf_data = int(cfg.sf)

    # --- Preamble (fixed SF) ---
    pn_preamble = generate_m_sequence_by_sf(preamble_sf).astype(np.int8)
    preamble_symbols_count = 32  # last 2 carry SF signaling
    rng_pre = np.random.default_rng(cfg.rng_seed + 12345)
    # Generate first 30 preamble symbols randomly
    preamble_bits = rng_pre.integers(
        0, 2, size=2 * (preamble_symbols_count - 2), dtype=np.int8,
    )
    preamble_syms = bits_to_qpsk(preamble_bits)
    # Append SF signaling symbols
    sf_syms = _encode_sf_to_symbols(sf_data)
    expected_preamble_symbols = np.concatenate([preamble_syms, sf_syms])
    preamble_chips = dsss_spread(expected_preamble_symbols, pn_chips=pn_preamble, sf=preamble_sf).astype(np.complex64)

    # --- Data (adaptive SF) ---
    pn_data = _generate_data_pn(sf_data)
    bits = rng.integers(0, 2, size=cfg.bits_per_frame, dtype=np.int8)
    qpsk = bits_to_qpsk(bits)
    chips_data = dsss_spread(qpsk, pn_chips=pn_data, sf=sf_data)
    data_chips_len = int(chips_data.size)
    chips = np.concatenate([preamble_chips, chips_data])

    # --- m-CAP modulation ---
    tx, _ = mcap_modulate_subbands(
        chips=chips,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
    )

    # --- FSO channel ---
    rx, turb = apply_fso_channel(
        tx_waveform=tx,
        distance_m=cfg.distance_m,
        visibility_km=cfg.visibility_km,
        cn2=cfg.cn2,
        wavelength_m=cfg.constants.wavelength_m,
        rng=rng,
        snr_db=snr_db,
        geometric_gain=cfg.geometric_gain,
    )

    # --- Sync & equalize (always on preamble SF) ---
    (
        timing_phase_best,
        chip_offset_best,
        g_hat,
        pre_syms_rx,
        _,  # pre_syms_rx_eq
        chips_rx_best,
    ) = sync_and_equalize_mcap_dsss(
        rx_waveform=rx,
        preamble_chips=preamble_chips,
        expected_preamble_symbols=expected_preamble_symbols,
        pn=pn_preamble,
        total_chips=chips.size,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
        sf=preamble_sf,
        equalizer_mode=cfg.equalizer_mode,
    )

    # --- Decode SF from received preamble ---
    sf_decoded = _decode_sf_from_symbols(pre_syms_rx[-2:])

    # --- Extract and equalize data chips ---
    chips_data_eq = extract_and_equalize_data_chips(
        chips_rx_best,
        chip_offset=chip_offset_best,
        preamble_len=int(preamble_chips.size),
        data_len=data_chips_len,
        g_hat=g_hat,
    )

    # --- Despread data with decoded SF ---
    pn_data_rx = _generate_data_pn(sf_decoded)
    rec_sym = dsss_despread(chips_data_eq, pn=pn_data_rx, sf=sf_decoded)

    # --- BER ---
    bits_hat = qpsk_hard_demod(rec_sym)
    n = min(bits.size, bits_hat.size)
    ber = np.mean(bits[:n] != bits_hat[:n])

    # --- Sensing diagnostics ---
    # Estimate attenuation from preamble waveform (raw I/Q, coherent matched filter).
    # Reconstruct the preamble waveform locally from known preamble_chips to determine
    # its sample length, then extract the matching segment from the full-frame tx/rx
    # waveforms (which includes data-chip ISI at the tail — correctly accounted for in
    # the coherent inner product since both tx and rx share the same ISI).
    # Channel: rx = tx * sqrt(turb * atten) + noise (field-amplitude domain, preamble at sample 0).
    _tx_pre, _ = mcap_modulate_subbands(
        chips=preamble_chips,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
    )
    pre_wf_len = int(np.asarray(_tx_pre).size)
    tx_pre = tx[:pre_wf_len]
    rx_pre = rx[:pre_wf_len]
    attenuation_hat = estimate_attenuation_coeff(
        preamble_rx_waveform=rx_pre,
        preamble_tx_waveform=tx_pre,
        distance_m=cfg.distance_m,
    )
    si = scintillation_index(np.abs(turb))

    # --- Correlation peak for ToF jitter ---
    if cfg.dual_moment_enabled:
        # Use an extended window so correlation has room for jitter on both sides
        _jit_extra = 128
        pre_end = min(len(chips_rx_best), chip_offset_best + preamble_chips.size + _jit_extra)
        pre_chips_raw = chips_rx_best[chip_offset_best:pre_end]
        # Pad zeros on left so the baseline peak is at position _jit_extra
        pre_chips_raw = np.concatenate([
            np.zeros(_jit_extra, dtype=pre_chips_raw.dtype),
            pre_chips_raw,
        ])
        if pre_chips_raw.size >= preamble_chips.size:
            corr = np.correlate(pre_chips_raw, preamble_chips, mode="valid")
            peak_idx = int(np.argmax(np.abs(corr)))

            # Synthetic timing jitter injection (for dual-moment algorithm validation)
            if cfg.synthesis_timing_jitter_enabled:
                jitter = int(round(rng.normal(0, cfg.synthesis_timing_jitter_samples)))
                peak_idx += jitter
                peak_idx = max(0, min(peak_idx, len(corr) - 1))

            _add_peak(peak_idx)

    # --- Cn2 estimation (optional, for dual-moment callers) ---
    if return_cn2:
        peaks_arr = np.array(get_peak_buffer(), dtype=float)
        sigma_tau2 = estimate_tof_jitter_from_correlation(peaks_arr)
        cn2_hat = estimate_cn2_dual_moment(
            sigma_i2=float(si),
            sigma_tau2_samples=sigma_tau2,
            distance_m=cfg.distance_m,
            wavelength_m=cfg.constants.wavelength_m,
            sampling_rate_hz=cfg.chip_rate_hz,
            rx_aperture_diameter_m=cfg.rx_aperture_diameter_m,
        )
        return float(ber), float(si), float(attenuation_hat), float(cn2_hat)

    return float(ber), float(si), float(attenuation_hat)

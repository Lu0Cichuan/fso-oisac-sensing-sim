from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.settings import build_default_config
from src.channel.fso_channel import apply_fso_channel
from src.receiver.demod import dsss_despread, qpsk_hard_demod
from src.receiver.sync_equalize import (
    extract_and_equalize_data_chips,
    sync_and_equalize_mcap_dsss,
)
from src.sensing.estimators import estimate_attenuation_coeff, scintillation_index
from src.transmitter.dsss import bits_to_qpsk, dsss_spread, generate_m_sequence
from src.transmitter.mcap import mcap_modulate_subbands


def run_once(
    snr_db: float,
    seed: int | None = None,
    bits_per_frame: int | None = None,
) -> tuple[float, float, float]:
    cfg = build_default_config()
    if bits_per_frame is not None:
        cfg.bits_per_frame = int(bits_per_frame)
    cfg._auto_derive_sampling()
    rng = np.random.default_rng(cfg.rng_seed if seed is None else seed)

    # Fixed preamble for sync + block gain equalization
    pn_order = int(np.ceil(np.log2(cfg.sf + 1)))
    pn = generate_m_sequence(order=pn_order).astype(np.int8)
    preamble_symbols_count = 32
    rng_pre = np.random.default_rng(cfg.rng_seed + 12345)
    preamble_bits = rng_pre.integers(0, 2, size=2 * preamble_symbols_count, dtype=np.int8)
    expected_preamble_symbols = bits_to_qpsk(preamble_bits)
    preamble_chips = dsss_spread(expected_preamble_symbols, pn_chips=pn, sf=cfg.sf).astype(np.complex64)

    bits = rng.integers(0, 2, size=cfg.bits_per_frame, dtype=np.int8)
    qpsk = bits_to_qpsk(bits)
    chips_data = dsss_spread(qpsk, pn_chips=pn, sf=cfg.sf)
    data_chips_len = int(chips_data.size)
    chips = np.concatenate([preamble_chips, chips_data])
    tx, _ = mcap_modulate_subbands(
        chips=chips,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
    )

    rx, turb = apply_fso_channel(
        tx_waveform=tx,
        distance_m=cfg.distance_m,
        visibility_km=cfg.visibility_km,
        cn2=cfg.cn2,
        wavelength_m=cfg.constants.wavelength_m,
        rng=rng,
        snr_db=snr_db,
    )

    (
        timing_phase_best,
        chip_offset_best,
        g_hat,
        _,  # pre_syms_rx
        _,  # pre_syms_rx_eq
        chips_rx_best,
    ) = sync_and_equalize_mcap_dsss(
        rx_waveform=rx,
        preamble_chips=preamble_chips,
        expected_preamble_symbols=expected_preamble_symbols,
        pn=pn,
        total_chips=chips.size,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
        sf=cfg.sf,
        equalizer_mode=cfg.equalizer_mode,
    )

    chips_data_eq = extract_and_equalize_data_chips(
        chips_rx_best,
        chip_offset=chip_offset_best,
        preamble_len=int(preamble_chips.size),
        data_len=data_chips_len,
        g_hat=g_hat,
    )
    rec_sym = dsss_despread(chips_data_eq, pn=pn, sf=cfg.sf)
    bits_hat = qpsk_hard_demod(rec_sym)
    n = min(bits.size, bits_hat.size)
    ber = np.mean(bits[:n] != bits_hat[:n])

    attenuation_hat = estimate_attenuation_coeff(
        rx_power=np.abs(rx), tx_power=np.abs(tx), distance_km=cfg.distance_m / 1000.0
    )
    si = scintillation_index(np.abs(turb))

    return float(ber), float(si), float(attenuation_hat)


def main() -> None:
    snr_grid = np.arange(4, 21, 2, dtype=float)
    ber_curve = []
    base_seed = 20260331
    for i, snr_db in enumerate(snr_grid):
        ber, _, _ = run_once(snr_db=snr_db, seed=base_seed + i)
        ber_curve.append(ber)
        print(f"SNR={snr_db:>4.1f} dB, BER={ber:.3e}")

    ber_min = float(np.min(ber_curve))
    best_snr = float(snr_grid[int(np.argmin(ber_curve))])
    ber, si, attenuation_hat = run_once(snr_db=best_snr, seed=base_seed + 100)
    print("Phase 5 integrated link (m-CAP + DSSS + FSO + sensing)")
    print(f"Best BER={ber_min:.3e} at SNR={best_snr:.1f} dB")
    print(f"Sensing: scintillation index={si:.4f}, attenuation coeff est={attenuation_hat:.4f} km^-1")
    if ber_min <= 1e-6:
        print("Status: weak-turbulence BER target (<=1e-6) reached in current sweep.")
    else:
        print("Status: BER target not yet reached, increase SNR/frame length or improve sync/equalization.")


if __name__ == "__main__":
    main()

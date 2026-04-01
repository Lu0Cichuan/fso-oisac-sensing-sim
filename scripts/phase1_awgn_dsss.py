from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.settings import build_default_config
from src.channel.awgn import add_awgn
from src.receiver.demod import dsss_despread, qpsk_hard_demod
from src.transmitter.dsss import bits_to_qpsk, dsss_spread, generate_m_sequence


def _out_dir() -> Path:
    return Path(os.environ.get("FSO_OUT_DIR", str(ROOT)))


def _save_plots_enabled() -> bool:
    return os.environ.get("FSO_SAVE_PLOTS", "1") not in {"0", "false", "False"}


def run_phase1() -> dict[str, np.ndarray]:
    cfg = build_default_config()
    cfg._auto_derive_sampling()
    rng = np.random.default_rng(cfg.rng_seed)

    bits_tx = rng.integers(0, 2, size=cfg.bits_per_frame, dtype=np.int8)
    syms = bits_to_qpsk(bits_tx)
    pn = generate_m_sequence(order=5)
    chips = dsss_spread(syms, pn_chips=pn, sf=cfg.sf)

    snr_db_grid = np.arange(-24, 9, 2, dtype=float)
    ber = np.zeros_like(snr_db_grid, dtype=float)
    for i, snr_db in enumerate(snr_db_grid):
        rx = add_awgn(chips, snr_db=snr_db, rng=rng)
        rec_sym = dsss_despread(rx, pn=pn, sf=cfg.sf)
        bits_rx = qpsk_hard_demod(rec_sym)
        n = min(bits_rx.size, bits_tx.size)
        ber[i] = np.mean(bits_rx[:n] != bits_tx[:n])
    return {"snr_db": snr_db_grid, "ber": ber}


def main() -> None:
    out = run_phase1()
    print("Phase 1 BER curve")
    for snr, ber in zip(out["snr_db"], out["ber"]):
        print(f"SNR={snr:>4.1f} dB, BER={ber:.3e}")

    plt.figure(figsize=(6, 4))
    plt.semilogy(out["snr_db"], np.maximum(out["ber"], 1e-8), marker="o")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("Phase 1: BER vs SNR (QPSK-DSSS, AWGN)")
    if _save_plots_enabled():
        out_path = _out_dir() / "phase1_ber_curve.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(out_path, dpi=140)
        print(f"Saved plot: {out_path}")
    else:
        print("Plot saving disabled (FSO_SAVE_PLOTS=0).")


if __name__ == "__main__":
    main()

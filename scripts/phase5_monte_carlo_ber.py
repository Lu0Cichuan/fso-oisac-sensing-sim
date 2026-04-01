from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase5_integration import run_once


def main() -> None:
    snr_grid = np.arange(2, 13, 2, dtype=float)
    trials = 12
    base_seed = 20260401
    mean_ber = np.zeros_like(snr_grid, dtype=float)
    p90_ber = np.zeros_like(snr_grid, dtype=float)

    for i, snr in enumerate(snr_grid):
        vals = []
        for t in range(trials):
            ber, _, _ = run_once(snr_db=float(snr), seed=base_seed + i * 100 + t)
            vals.append(ber)
        vals = np.array(vals, dtype=float)
        mean_ber[i] = np.mean(vals)
        p90_ber[i] = np.quantile(vals, 0.9)
        print(f"SNR={snr:>4.1f} dB | mean BER={mean_ber[i]:.3e} | p90 BER={p90_ber[i]:.3e}")

    plt.figure(figsize=(6.5, 4))
    plt.semilogy(snr_grid, np.maximum(mean_ber, 1e-8), "o-", label="Mean BER")
    plt.semilogy(snr_grid, np.maximum(p90_ber, 1e-8), "s--", label="P90 BER")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("Phase 5 Monte-Carlo BER (m-CAP + DSSS + FSO)")
    plt.legend()
    save_plots = os.environ.get("FSO_SAVE_PLOTS", "1") not in {"0", "false", "False"}
    out_dir = Path(os.environ.get("FSO_OUT_DIR", str(ROOT)))
    out_dir.mkdir(parents=True, exist_ok=True)
    if save_plots:
        out = out_dir / "phase5_monte_carlo_ber.png"
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        print(f"Saved plot: {out}")
    else:
        print("Plot saving disabled (FSO_SAVE_PLOTS=0).")


if __name__ == "__main__":
    main()

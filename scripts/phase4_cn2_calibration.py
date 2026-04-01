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
from src.channel.turbulence import sample_gamma_gamma, gamma_gamma_params
from src.sensing.estimators import (
    estimate_cn2_from_scintillation,
    scintillation_index,
    theoretical_scintillation_index,
)


def main() -> None:
    cfg = build_default_config()
    rng = np.random.default_rng(cfg.rng_seed)
    cn2_true = np.logspace(-16.5, -13.0, 18)
    cn2_hat = np.zeros_like(cn2_true)
    sigma_emp = np.zeros_like(cn2_true)
    sigma_th = np.zeros_like(cn2_true)

    for i, c in enumerate(cn2_true):
        a, b = gamma_gamma_params(cn2=float(c), wavelength_m=cfg.constants.wavelength_m, distance_m=cfg.distance_m)
        gain = sample_gamma_gamma(size=80_000, alpha=a, beta=b, rng=rng)
        sigma_emp[i] = scintillation_index(gain)
        sigma_th[i] = theoretical_scintillation_index(a, b)
        cn2_hat[i] = estimate_cn2_from_scintillation(
            sigma_i2_measured=sigma_emp[i],
            wavelength_m=cfg.constants.wavelength_m,
            distance_m=cfg.distance_m,
        )

    order_err = np.abs(np.log10(cn2_hat) - np.log10(cn2_true))
    median_err = float(np.median(order_err))
    p90_err = float(np.quantile(order_err, 0.9))
    print(f"Median order error: {median_err:.3f}")
    print(f"P90 order error: {p90_err:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].loglog(cn2_true, sigma_emp, "o-", label="Empirical sigma_I^2")
    ax[0].loglog(cn2_true, sigma_th, "s--", label="Theoretical sigma_I^2")
    ax[0].grid(True, which="both", ls="--", alpha=0.5)
    ax[0].set_xlabel("True Cn2")
    ax[0].set_ylabel("Scintillation index")
    ax[0].legend()

    ax[1].loglog(cn2_true, cn2_hat, "o-", label="Estimated Cn2")
    ax[1].loglog(cn2_true, cn2_true, "k--", label="Ideal y=x")
    ax[1].grid(True, which="both", ls="--", alpha=0.5)
    ax[1].set_xlabel("True Cn2")
    ax[1].set_ylabel("Estimated Cn2")
    ax[1].legend()
    fig.suptitle("Phase 4 Cn2 Calibration")
    out_dir = Path(os.environ.get("FSO_OUT_DIR", str(ROOT)))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_plots = os.environ.get("FSO_SAVE_PLOTS", "1") not in {"0", "false", "False"}
    if save_plots:
        out = out_dir / "phase4_cn2_calibration.png"
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        print(f"Saved plot: {out}")
    else:
        print("Plot saving disabled (FSO_SAVE_PLOTS=0).")

    metrics = out_dir / "phase4_cn2_metrics.csv"
    metrics.write_text(
        "metric,value\n"
        f"median_order_error,{median_err:.6f}\n"
        f"p90_order_error,{p90_err:.6f}\n",
        encoding="utf-8",
    )
    print(f"Saved metrics: {metrics}")


if __name__ == "__main__":
    main()

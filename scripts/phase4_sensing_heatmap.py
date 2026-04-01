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
from src.channel.fso_channel import beers_lambert_gain
from src.channel.turbulence import gamma_gamma_params, sample_gamma_gamma
from src.sensing.estimators import (
    estimate_attenuation_coeff,
    estimate_cn2_from_scintillation,
    scintillation_index,
)


def main() -> None:
    cfg = build_default_config()
    rng = np.random.default_rng(cfg.rng_seed)

    cn2_grid = np.logspace(-16.5, -13.5, 10)
    dist_grid = np.linspace(300, 1500, 10)
    err_order = np.zeros((cn2_grid.size, dist_grid.size), dtype=float)

    for i, cn2 in enumerate(cn2_grid):
        for j, dist in enumerate(dist_grid):
            a, b = gamma_gamma_params(cn2=float(cn2), wavelength_m=cfg.constants.wavelength_m, distance_m=float(dist))
            gain = sample_gamma_gamma(size=40_000, alpha=a, beta=b, rng=rng)
            tx = np.full_like(gain, fill_value=cfg.tx_power_w)
            att = beers_lambert_gain(distance_m=float(dist), visibility_km=cfg.visibility_km, wavelength_m=cfg.constants.wavelength_m)
            rx = tx * gain * att
            sigma_i2 = scintillation_index(rx)
            cn2_hat = estimate_cn2_from_scintillation(
                sigma_i2_measured=sigma_i2,
                wavelength_m=cfg.constants.wavelength_m,
                distance_m=float(dist),
            )
            # keep attenuation estimator in loop for joint sensing path consistency
            _ = estimate_attenuation_coeff(rx_power=rx, tx_power=tx, distance_km=float(dist) / 1000.0)
            err_order[i, j] = abs(np.log10(cn2_hat) - np.log10(cn2))

    plt.figure(figsize=(7, 5))
    im = plt.imshow(
        err_order,
        origin="lower",
        aspect="auto",
        extent=[dist_grid[0], dist_grid[-1], np.log10(cn2_grid[0]), np.log10(cn2_grid[-1])],
        cmap="magma_r",
    )
    plt.colorbar(im, label="|log10(Cn2_hat/Cn2_true)|")
    plt.xlabel("Distance (m)")
    plt.ylabel("log10(Cn2)")
    plt.title("Phase 4 Sensing Accuracy Heatmap (Cn2 order error)")
    out_dir = Path(os.environ.get("FSO_OUT_DIR", str(ROOT)))
    out_dir.mkdir(parents=True, exist_ok=True)
    save_plots = os.environ.get("FSO_SAVE_PLOTS", "1") not in {"0", "false", "False"}
    if save_plots:
        out = out_dir / "phase4_sensing_heatmap.png"
        plt.tight_layout()
        plt.savefig(out, dpi=150)
        print(f"Saved plot: {out}")
    else:
        print("Plot saving disabled (FSO_SAVE_PLOTS=0).")

    median_err = float(np.median(err_order))
    p90_err = float(np.quantile(err_order, 0.9))
    metrics = out_dir / "phase4_heatmap_metrics.csv"
    metrics.write_text(
        "metric,value\n"
        f"median_order_error,{median_err:.6f}\n"
        f"p90_order_error,{p90_err:.6f}\n",
        encoding="utf-8",
    )
    print(f"Heatmap median order error={median_err:.3f}")
    print(f"Saved metrics: {metrics}")


if __name__ == "__main__":
    main()

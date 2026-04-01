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
from src.channel.turbulence import gamma_gamma_params, gamma_gamma_pdf, sample_gamma_gamma


def _out_dir() -> Path:
    return Path(os.environ.get("FSO_OUT_DIR", str(ROOT)))


def _save_plots_enabled() -> bool:
    return os.environ.get("FSO_SAVE_PLOTS", "1") not in {"0", "false", "False"}


def main() -> None:
    cfg = build_default_config()
    rng = np.random.default_rng(cfg.rng_seed)
    alpha, beta = gamma_gamma_params(cfg.cn2, cfg.constants.wavelength_m, cfg.distance_m)
    gain = sample_gamma_gamma(size=200_000, alpha=alpha, beta=beta, rng=rng)
    scint_idx = np.var(gain) / (np.mean(gain) ** 2 + 1e-15)

    x = np.linspace(1e-3, np.quantile(gain, 0.995), 500)
    pdf = gamma_gamma_pdf(x, alpha, beta)

    plt.figure(figsize=(7, 4))
    plt.hist(gain, bins=120, density=True, alpha=0.45, label="Sampled gain")
    plt.plot(x, pdf, "r-", lw=1.4, label="Gamma-Gamma PDF")
    plt.grid(True, ls="--", alpha=0.5)
    plt.xlabel("Irradiance gain")
    plt.ylabel("PDF")
    plt.legend()
    plt.title("Phase 3: Gamma-Gamma Turbulence Statistics")

    print(f"alpha={alpha:.4f}, beta={beta:.4f}")
    print(f"mean={np.mean(gain):.4f}, scintillation index={scint_idx:.4f}")
    if _save_plots_enabled():
        out_path = _out_dir() / "phase3_turbulence_pdf.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(out_path, dpi=140)
        print(f"Saved plot: {out_path}")
    else:
        print("Plot saving disabled (FSO_SAVE_PLOTS=0).")


if __name__ == "__main__":
    main()

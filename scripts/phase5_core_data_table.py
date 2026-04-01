from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.phase5_integration import run_once


def main() -> None:
    snr_grid = np.arange(2, 13, 2, dtype=float)
    trials = 20
    base_seed = 20260402
    rows: list[dict[str, float]] = []

    for i, snr in enumerate(snr_grid):
        bers = []
        sis = []
        atts = []
        for t in range(trials):
            ber, si, att = run_once(snr_db=float(snr), seed=base_seed + i * 100 + t)
            bers.append(ber)
            sis.append(si)
            atts.append(att)
        row = {
            "snr_db": float(snr),
            "ber_mean": float(np.mean(bers)),
            "ber_p90": float(np.quantile(bers, 0.9)),
            "ber_min": float(np.min(bers)),
            "ber_max": float(np.max(bers)),
            "sigma_i2_mean": float(np.mean(sis)),
            "att_coeff_mean_km_inv": float(np.mean(atts)),
        }
        rows.append(row)
        print(
            f"SNR={snr:>4.1f} dB | BER(mean/p90)=({row['ber_mean']:.3e}/{row['ber_p90']:.3e}) | "
            f"sigmaI2={row['sigma_i2_mean']:.4f}"
        )

    out_dir = Path(os.environ.get("FSO_OUT_DIR", str(ROOT)))
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "phase5_core_data.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = out_dir / "phase5_core_data.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Phase 5 Core Data Table\n\n")
        f.write("| SNR(dB) | BER mean | BER P90 | BER min | BER max | sigma_I^2 mean | attenuation mean (km^-1) |\n")
        f.write("|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(
                f"| {r['snr_db']:.1f} | {r['ber_mean']:.3e} | {r['ber_p90']:.3e} | {r['ber_min']:.3e} | "
                f"{r['ber_max']:.3e} | {r['sigma_i2_mean']:.4f} | {r['att_coeff_mean_km_inv']:.4f} |\n"
            )
        f.write("\n## Auto Conclusions\n\n")
        hit_rows = [r for r in rows if r["ber_mean"] <= 1e-6]
        if hit_rows:
            best = hit_rows[0]
            f.write(
                f"- Weak-turbulence communication target met: BER_mean <= 1e-6 at "
                f"SNR={best['snr_db']:.1f} dB.\n"
            )
        else:
            f.write("- Weak-turbulence communication target not met in current SNR sweep.\n")
        avg_sigma = float(np.mean([r["sigma_i2_mean"] for r in rows]))
        f.write(f"- Mean scintillation index across sweep: {avg_sigma:.4f}.\n")

    print(f"Saved CSV: {csv_path}")
    print(f"Saved Markdown: {md_path}")


if __name__ == "__main__":
    main()

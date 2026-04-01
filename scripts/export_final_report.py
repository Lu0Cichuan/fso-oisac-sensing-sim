from __future__ import annotations

import csv
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_metrics_csv(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            out[row["metric"]] = float(row["value"])
    return out


def read_phase5_rows(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def main() -> None:
    out_dir = Path(os.environ.get("FSO_OUT_DIR", str(ROOT)))
    cn2_metrics = read_metrics_csv(out_dir / "phase4_cn2_metrics.csv")
    heat_metrics = read_metrics_csv(out_dir / "phase4_heatmap_metrics.csv")
    phase5_rows = read_phase5_rows(out_dir / "phase5_core_data.csv")

    report = out_dir / "final_report.md"
    with report.open("w", encoding="utf-8") as f:
        f.write("# FSO O-ISAC Final Report\n\n")
        f.write("## Artifacts\n\n")
        f.write("- BER curve: `phase1_ber_curve.png`\n")
        f.write("- m-CAP spectrum: `phase2_mcap_spectrum.png`\n")
        f.write("- Turbulence PDF: `phase3_turbulence_pdf.png`\n")
        f.write("- Cn2 calibration: `phase4_cn2_calibration.png`\n")
        f.write("- Sensing heatmap: `phase4_sensing_heatmap.png`\n")
        f.write("- Phase 5 BER benchmark: `phase5_monte_carlo_ber.png`\n")
        f.write("- Core data tables: `phase5_core_data.csv`, `phase5_core_data.md`\n\n")

        f.write("## Acceptance Summary\n\n")
        if cn2_metrics:
            median_cn2 = cn2_metrics.get("median_order_error", float("nan"))
            p90_cn2 = cn2_metrics.get("p90_order_error", float("nan"))
            f.write(f"- Cn2 calibration median order error: {median_cn2:.3f}\n")
            f.write(f"- Cn2 calibration P90 order error: {p90_cn2:.3f}\n")
            f.write(
                f"- Cn2 requirement (within 1 order) status: "
                f"{'PASS' if median_cn2 <= 1.0 else 'CHECK'}\n"
            )
        if heat_metrics:
            f.write(f"- Heatmap median order error: {heat_metrics.get('median_order_error', float('nan')):.3f}\n")

        if phase5_rows:
            hit = [r for r in phase5_rows if r["ber_mean"] <= 1e-6]
            if hit:
                f.write(f"- BER requirement (<=1e-6) first met at SNR={hit[0]['snr_db']:.1f} dB\n")
            else:
                f.write("- BER requirement (<=1e-6) not met in current sweep\n")
            best = min(phase5_rows, key=lambda r: r["ber_mean"])
            f.write(f"- Best BER mean in sweep: {best['ber_mean']:.3e} at SNR={best['snr_db']:.1f} dB\n")

        f.write("\n## Notes\n\n")
        f.write(
            "- Report values are auto-generated from the latest pipeline outputs. "
            "Re-run `python scripts/run_all_phases.py` before final submission.\n"
        )

    print(f"Saved report: {report}")


if __name__ == "__main__":
    main()

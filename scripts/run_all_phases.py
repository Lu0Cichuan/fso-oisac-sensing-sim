from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PHASE_SCRIPTS = [
    "scripts/phase1_awgn_dsss.py",
    "scripts/phase2_mcap_spectrum.py",
    "scripts/phase3_turbulence_stats.py",
    "scripts/phase4_sensing_demo.py",
    "scripts/phase4_cn2_calibration.py",
    "scripts/phase4_sensing_heatmap.py",
    "scripts/phase5_integration.py",
    "scripts/phase5_monte_carlo_ber.py",
    "scripts/phase5_core_data_table.py",
    "scripts/export_final_report.py",
]


def run_script(rel_path: str) -> int:
    path = ROOT / rel_path
    print(f"\n===== Running {rel_path} =====")
    proc = subprocess.run([sys.executable, str(path)], cwd=ROOT, check=False)
    return int(proc.returncode)


def main() -> None:
    exit_codes = []
    for script in PHASE_SCRIPTS:
        code = run_script(script)
        exit_codes.append(code)
        if code != 0:
            print(f"FAILED: {script} (exit={code})")
            break
    if all(c == 0 for c in exit_codes):
        print("\nAll phases completed successfully.")
    else:
        print("\nPipeline stopped due to failure.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()

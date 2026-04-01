from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

STEP_TO_SCRIPT: dict[str, str] = {
    "phase1": "scripts/phase1_awgn_dsss.py",
    "phase2": "scripts/phase2_mcap_spectrum.py",
    "phase3": "scripts/phase3_turbulence_stats.py",
    "phase4_demo": "scripts/phase4_sensing_demo.py",
    "phase4_cn2": "scripts/phase4_cn2_calibration.py",
    "phase4_heatmap": "scripts/phase4_sensing_heatmap.py",
    "phase5": "scripts/phase5_integration.py",
    "phase5_mc": "scripts/phase5_monte_carlo_ber.py",
    "phase5_table": "scripts/phase5_core_data_table.py",
    "report": "scripts/export_final_report.py",
}

DEFAULT_STEPS = [
    "phase1",
    "phase2",
    "phase3",
    "phase4_demo",
    "phase4_cn2",
    "phase4_heatmap",
    "phase5",
    "phase5_mc",
    "phase5_table",
    "report",
]


def _load_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _get_nested(raw: dict[str, Any], *keys: str) -> Any:
    cur: Any = raw
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _resolve_steps(args_steps: str | None, file_cfg: dict[str, Any]) -> list[str]:
    steps_from_file = _get_nested(file_cfg, "steps")
    if args_steps is not None:
        steps = [s.strip() for s in args_steps.split(",") if s.strip()]
    elif isinstance(steps_from_file, list):
        steps = [str(s).strip() for s in steps_from_file if str(s).strip()]
    elif isinstance(steps_from_file, str):
        steps = [s.strip() for s in steps_from_file.split(",") if s.strip()]
    else:
        steps = list(DEFAULT_STEPS)

    unknown = [s for s in steps if s not in STEP_TO_SCRIPT]
    if unknown:
        raise SystemExit(f"Unknown steps: {unknown}. Valid: {list(STEP_TO_SCRIPT.keys())}")
    return steps


def _pick(cli_val: Any, file_cfg: dict[str, Any], file_path: list[str], default: Any = None) -> Any:
    """Resolve config value by precedence: CLI > file > default."""
    if cli_val is not None:
        return cli_val
    v = _get_nested(file_cfg, *file_path)
    return default if v is None else v


def _set_env_if_not_none(env: dict[str, str], key: str, val: Any) -> None:
    if val is None:
        return
    env[key] = str(val)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="simulate",
        description="FSO O-ISAC simulation entry for flow control.",
    )
    p.add_argument(
        "--steps",
        type=str,
        default=None,
        help="Comma-separated steps. Options: " + ", ".join(STEP_TO_SCRIPT.keys()),
    )
    p.add_argument(
        "--outdir",
        type=str,
        default=None,
        help="Output directory for artifacts (plots/CSVs/report).",
    )
    p.add_argument(
        "--no-plots",
        action="store_true",
        default=None,
        help="Disable saving plots (still prints numeric outputs).",
    )
    p.add_argument(
        "--fail-fast",
        action="store_true",
        default=None,
        help="Stop on first failing step.",
    )
    p.add_argument("--distance-m", type=float, default=None, help="Override link distance (m).")
    p.add_argument("--cn2", type=float, default=None, help="Override turbulence strength Cn2.")
    p.add_argument("--visibility-km", type=float, default=None, help="Override visibility (km).")
    p.add_argument("--wavelength-m", type=float, default=None, help="Override wavelength (m).")
    p.add_argument("--bits-per-frame", type=int, default=None, help="Override bits per frame.")
    p.add_argument("--sf", type=int, default=None, help="Override DSSS spreading factor.")
    p.add_argument("--rng-seed", type=int, default=None, help="Override RNG seed.")
    p.add_argument("--rb-bps", type=float, default=None, help="Override bitrate Rb (bps).")
    p.add_argument("--oversampling", type=int, default=None, help="Override oversampling factor.")
    p.add_argument("--num-subbands", type=int, default=None, help="Override m-CAP subbands count.")
    p.add_argument("--tx-power-w", type=float, default=None, help="Override transmit power (W).")
    p.add_argument("--rx-aperture-gain", type=float, default=None, help="Override receiver aperture gain.")
    p.add_argument("--srrc-rolloff", type=float, default=None, help="Override SRRC rolloff alpha.")
    p.add_argument("--srrc-span-symbols", type=int, default=None, help="Override SRRC span (symbols).")
    p.add_argument(
        "--equalizer-mode",
        type=str,
        default=None,
        choices=["clip", "mmse"],
        help="Override receiver equalizer mode.",
    )
    return p.parse_args()


def run_script(rel_path: str, env: dict[str, str]) -> int:
    path = ROOT / rel_path
    print(f"\n===== Running {rel_path} =====")
    proc = subprocess.run([sys.executable, str(path)], cwd=ROOT, check=False, env=env)
    return int(proc.returncode)


def main() -> None:
    args = parse_args()
    # 1) Load optional config file.
    file_cfg = _load_optional_json(ROOT / "simulate_config.json")
    steps = _resolve_steps(args.steps, file_cfg)

    env = dict(os.environ)
    outdir_final = _pick(args.outdir, file_cfg, ["outdir"], default=str(ROOT))
    env["FSO_OUT_DIR"] = str(Path(str(outdir_final)).resolve())

    no_plots_final = _pick(args.no_plots, file_cfg, ["no_plots"], default=False)
    env["FSO_SAVE_PLOTS"] = "0" if bool(no_plots_final) else "1"

    fail_fast_final = _pick(args.fail_fast, file_cfg, ["fail_fast"], default=False)

    # 2) resolve system parameters: CLI > config file > defaults (SystemConfig)
    overrides: list[tuple[str, Any, list[str]]] = [
        ("FSO_CFG_DISTANCE_M", args.distance_m, ["system", "distance_m"]),
        ("FSO_CFG_CN2", args.cn2, ["system", "cn2"]),
        ("FSO_CFG_VISIBILITY_KM", args.visibility_km, ["system", "visibility_km"]),
        ("FSO_CFG_BITS_PER_FRAME", args.bits_per_frame, ["system", "bits_per_frame"]),
        ("FSO_CFG_SF", args.sf, ["system", "sf"]),
        ("FSO_CFG_RNG_SEED", args.rng_seed, ["system", "rng_seed"]),
        ("FSO_CFG_RB_BPS", args.rb_bps, ["system", "rb_bps"]),
        ("FSO_CFG_OVERSAMPLING", args.oversampling, ["system", "oversampling"]),
        ("FSO_CFG_NUM_SUBBANDS", args.num_subbands, ["system", "num_subbands"]),
        ("FSO_CFG_TX_POWER_W", args.tx_power_w, ["system", "tx_power_w"]),
        ("FSO_CFG_RX_APERTURE_GAIN", args.rx_aperture_gain, ["system", "rx_aperture_gain"]),
        ("FSO_CFG_SRRC_ROLLOFF", args.srrc_rolloff, ["system", "srrc_rolloff"]),
        ("FSO_CFG_SRRC_SPAN_SYMBOLS", args.srrc_span_symbols, ["system", "srrc_span_symbols"]),
        ("FSO_CFG_EQUALIZER_MODE", args.equalizer_mode, ["system", "equalizer_mode"]),
    ]
    for env_key, cli_val, file_path in overrides:
        _set_env_if_not_none(env, env_key, _pick(cli_val, file_cfg, file_path))

    # Physical constant overrides (from config file).
    _set_env_if_not_none(env, "FSO_CONST_WAVELENGTH_M", _pick(args.wavelength_m, file_cfg, ["constants", "wavelength_m"]))

    # 3) resolve physical constants from config (if present)
    #    (no CLI overrides added for these right now; but config should fully control them)
    const_map = {
        "c": "FSO_CONST_C",
        "wavelength_m": "FSO_CONST_WAVELENGTH_M",
        "refractive_index_structure_default": "FSO_CONST_REFRACTIVE_INDEX_STRUCTURE_DEFAULT",
        "q_e": "FSO_CONST_Q_E",
        "k_b": "FSO_CONST_K_B",
        "temperature_k": "FSO_CONST_TEMPERATURE_K",
    }
    for key, env_key in const_map.items():
        _set_env_if_not_none(env, env_key, _get_nested(file_cfg, "constants", key))

    outdir = Path(env["FSO_OUT_DIR"])
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {outdir}")
    print(f"Save plots: {env['FSO_SAVE_PLOTS']}")
    print(f"Fail fast: {bool(fail_fast_final)}")
    print(
        "Config overrides: "
        f"distance_m={env.get('FSO_CFG_DISTANCE_M', 'default')}, "
        f"cn2={env.get('FSO_CFG_CN2', 'default')}, "
        f"visibility_km={env.get('FSO_CFG_VISIBILITY_KM', 'default')}, "
        f"wavelength_m={env.get('FSO_CONST_WAVELENGTH_M', 'default')}, "
        f"sf={env.get('FSO_CFG_SF', 'default')}, "
        f"bits_per_frame={env.get('FSO_CFG_BITS_PER_FRAME', 'default')}, "
        f"rng_seed={env.get('FSO_CFG_RNG_SEED', 'default')}, "
        f"equalizer_mode={env.get('FSO_CFG_EQUALIZER_MODE', 'default')}"
    )
    print(f"Steps: {steps}")

    failures: list[tuple[str, int]] = []
    for step in steps:
        code = run_script(STEP_TO_SCRIPT[step], env=env)
        if code != 0:
            failures.append((step, code))
            print(f"FAILED step={step} exit={code}")
            if bool(fail_fast_final):
                break

    if failures:
        raise SystemExit(1)

    print("\nSimulation completed successfully.")


if __name__ == "__main__":
    main()


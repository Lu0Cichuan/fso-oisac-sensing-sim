from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import hashlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.settings import build_default_config
from src.channel.awgn import add_awgn
from src.channel.fso_channel import apply_fso_channel
from src.receiver.demod import dsss_despread, qpsk_hard_demod
from src.receiver.mcap import mcap_demodulate_to_chips
from src.receiver.sync_equalize import (
    extract_and_equalize_data_chips,
    sync_and_equalize_mcap_dsss,
)
from src.transmitter.dsss import bits_to_qpsk, dsss_spread, generate_m_sequence
from src.transmitter.mcap import mcap_modulate_subbands


@dataclass(frozen=True)
class Task1Config:
    distance_start_m: int = 500
    distance_end_m: int = 1500
    step_m: int = 1
    snr_db: float = 12.0
    preamble_chips: int = 1024
    guard_chips: int = 256


@dataclass(frozen=True)
class Task2Config:
    snr_db: float = 6.0
    # 更大规模仿真：提高每个 Cn2 的试验次数，减小统计抖动
    trials_per_cn2: int = 40
    ber_threshold: float = 1e-6
    turbulence_refs: tuple[float, float, float] = (1e-16, 1e-14, 1e-13)


@dataclass(frozen=True)
class Task3Config:
    sf_values: tuple[int, int, int] = (16, 31, 63)
    snr_start_db: int = -20
    snr_end_db: int = 20
    snr_step_db: int = 1
    bits_per_frame: int = 2**15
    gain_ber_target: float = 1e-3


@dataclass(frozen=True)
class ScanAxis:
    name: str
    values: np.ndarray


@dataclass(frozen=True)
class ScanConfig:
    scan_name: str
    outdir: Path
    trials_per_point: int
    metrics: tuple[str, ...]
    axes: tuple[ScanAxis, ...]
    seed: int = 20260410
    ber_threshold: float = 1e-6
    max_workers: int = 1
    resume: bool = True
    checkpoint_every: int = 25
    retry_failed: int = 0
    allow_resume_mismatch: bool = False


def _ensure_outdir(outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)


def _corr_offset_fft(rx: np.ndarray, preamble: np.ndarray) -> int:
    """
    通过频域卷积实现相关峰搜索，返回帧起始点偏移。

    物理意义: 利用已知前导序列的自相关峰，完成到达时延/帧同步估计。
    """
    # corr[k] = sum_n rx[k+n] * conj(preamble[n])
    h = np.conj(preamble[::-1])
    # Use NumPy FFT convolution to avoid heavy SciPy dependency (also safer for multiprocessing on Windows).
    n = int(1 << int(np.ceil(np.log2(rx.size + h.size - 1))))
    y_full = np.fft.ifft(np.fft.fft(rx, n) * np.fft.fft(h, n))[: rx.size + h.size - 1]
    # "valid" slice for convolution of rx (*) h:
    # valid indices are [len(h)-1, ..., len(rx)-1]
    corr_full = y_full[h.size - 1 : rx.size]
    return int(np.argmax(np.abs(corr_full)))


def task1_distance_ranging(outdir: Path, cfg1: Task1Config, seed: int = 20260403) -> None:
    """
    扫描链路距离，观测测距估计与真值关系，输出MSE与最大误差。
    """
    cfg = build_default_config()
    rng = np.random.default_rng(seed)

    pn = generate_m_sequence(order=5)
    preamble_bits = rng.integers(0, 2, size=2 * (cfg1.preamble_chips // cfg.sf + 1), dtype=np.int8)
    preamble_syms = bits_to_qpsk(preamble_bits)
    preamble_chips = dsss_spread(preamble_syms, pn_chips=pn, sf=cfg.sf)[: cfg1.preamble_chips]
    preamble = preamble_chips.astype(np.complex64)

    distances = np.arange(cfg1.distance_start_m, cfg1.distance_end_m + 1, cfg1.step_m, dtype=float)
    d_hat = np.zeros_like(distances)

    for i, d in enumerate(distances):
        delay_samples = int(round((2.0 * d / cfg.constants.c) * cfg.fs_hz))
        delay_chips = int(round(delay_samples / (cfg.fs_hz / cfg.chip_rate_hz)))
        delay_chips = max(delay_chips, 0)

        rx_len = delay_chips + cfg1.guard_chips + preamble.size + cfg1.guard_chips
        rx = rng.normal(scale=0.0, size=rx_len).astype(np.complex64)
        rx[delay_chips + cfg1.guard_chips : delay_chips + cfg1.guard_chips + preamble.size] = preamble
        rx = add_awgn(rx, snr_db=cfg1.snr_db, rng=rng).astype(np.complex64)

        off = _corr_offset_fft(rx, preamble)
        tof_delay_chips = max(off - cfg1.guard_chips, 0)
        chip_dt = 1.0 / cfg.chip_rate_hz
        tof_seconds = tof_delay_chips * chip_dt
        d_hat[i] = cfg.constants.c * tof_seconds / 2.0

    err = d_hat - distances
    mse = float(np.mean(err**2))
    max_abs = float(np.max(np.abs(err)))

    with (outdir / "task1_distance_ranging_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["mse_m2", f"{mse:.6e}"])
        w.writerow(["max_abs_error_m", f"{max_abs:.6e}"])

    with (outdir / "task1_distance_ranging.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["distance_true_m", "distance_hat_m", "error_m"])
        for dt, dh, e in zip(distances, d_hat, err):
            w.writerow([f"{dt:.3f}", f"{dh:.3f}", f"{e:.6f}"])

    plt.figure(figsize=(7, 4.5))
    plt.plot(distances, distances, "k--", lw=1.2, label="Ideal y=x")
    plt.plot(distances, d_hat, "b-", lw=1.2, label="Estimated distance")
    plt.grid(True, ls="--", alpha=0.5)
    plt.xlabel("True distance (m)")
    plt.ylabel("Estimated distance (m)")
    plt.title(f"Task 1: Ranging vs Distance (SNR={cfg1.snr_db:.1f} dB)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "task1_ranging_curve.png", dpi=160)

    plt.figure(figsize=(7, 3.8))
    plt.plot(distances, err, "r-", lw=1.0)
    plt.grid(True, ls="--", alpha=0.5)
    plt.xlabel("True distance (m)")
    plt.ylabel("Error (m)")
    plt.title(f"Task 1: Ranging Error (MSE={mse:.3e} m^2, Max|e|={max_abs:.3e} m)")
    plt.tight_layout()
    plt.savefig(outdir / "task1_ranging_error.png", dpi=160)

    print(f"[Task1] MSE={mse:.3e} m^2, Max|e|={max_abs:.3e} m")
    print(f"[Task1] Saved: task1_ranging_curve.png, task1_ranging_error.png, CSV+metrics")


def _run_mcap_dsss_once(cfg, snr_db: float, rng: np.random.Generator) -> float:
    bits = rng.integers(0, 2, size=cfg.bits_per_frame, dtype=np.int8)
    qpsk = bits_to_qpsk(bits)
    # PN长度需满足SF，避免扩频因子变化时出错
    pn_order = int(np.ceil(np.log2(cfg.sf + 1)))
    pn = generate_m_sequence(order=pn_order)
    chips = dsss_spread(qpsk, pn_chips=pn, sf=cfg.sf)
    tx, _ = mcap_modulate_subbands(
        chips=chips,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
    )
    rx, _ = apply_fso_channel(
        tx_waveform=tx,
        distance_m=cfg.distance_m,
        visibility_km=cfg.visibility_km,
        cn2=cfg.cn2,
        wavelength_m=cfg.constants.wavelength_m,
        rng=rng,
        snr_db=snr_db,
    )
    rec_chips = mcap_demodulate_to_chips(
        rx_waveform=rx,
        total_chips=chips.size,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
    )
    rec_sym = dsss_despread(rec_chips, pn=pn, sf=cfg.sf)
    bits_hat = qpsk_hard_demod(rec_sym)
    n = min(bits.size, bits_hat.size)
    return float(np.mean(bits[:n] != bits_hat[:n]))


def _run_mcap_dsss_frame_once(
    cfg,
    snr_db: float,
    rng: np.random.Generator,
    *,
    pn: np.ndarray,
    preamble_chips: np.ndarray,
    expected_preamble_symbols: np.ndarray,
    data_chips_len: int,
) -> float:
    """One BER trial with preamble-based synchronization and block gain equalization."""
    bits = rng.integers(0, 2, size=cfg.bits_per_frame, dtype=np.int8)
    qpsk_data = bits_to_qpsk(bits)
    data_chips = dsss_spread(qpsk_data, pn_chips=pn, sf=cfg.sf)
    frame_chips = np.concatenate([preamble_chips, data_chips])

    tx, _ = mcap_modulate_subbands(
        chips=frame_chips,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
    )
    rx, _ = apply_fso_channel(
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
        total_chips=frame_chips.size,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
        sf=cfg.sf,
        equalizer_mode=cfg.equalizer_mode,
    )

    data_chips_eq = extract_and_equalize_data_chips(
        chips_rx_best,
        chip_offset=chip_offset_best,
        preamble_len=int(preamble_chips.size),
        data_len=int(data_chips_len),
        g_hat=g_hat,
    )
    rec_sym = dsss_despread(data_chips_eq, pn=pn, sf=cfg.sf)
    bits_hat = qpsk_hard_demod(rec_sym)
    n = min(bits.size, bits_hat.size)
    return float(np.mean(bits[:n] != bits_hat[:n]))


def _axis_values_from_dict(raw: dict) -> np.ndarray:
    if "values" in raw:
        return np.array(raw["values"], dtype=float)
    mode = str(raw.get("mode", "linspace")).lower()
    if mode == "linspace":
        return np.linspace(float(raw["start"]), float(raw["stop"]), int(raw["num"]), dtype=float)
    if mode == "logspace":
        return np.logspace(float(raw["start_exp"]), float(raw["stop_exp"]), int(raw["num"]), dtype=float)
    if mode == "arange":
        return np.arange(float(raw["start"]), float(raw["stop"]) + 1e-12, float(raw["step"]), dtype=float)
    raise ValueError(f"Unsupported axis mode: {mode}")


def load_scan_config(path: Path) -> ScanConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    axes_raw = raw.get("axes", [])
    if not axes_raw:
        raise ValueError("scan config must contain non-empty 'axes'.")
    axes = []
    for ax in axes_raw:
        name = str(ax["name"])
        vals = _axis_values_from_dict(ax)
        if vals.size == 0:
            raise ValueError(f"Axis '{name}' has empty values.")
        axes.append(ScanAxis(name=name, values=vals))
    return ScanConfig(
        scan_name=str(raw.get("scan_name", "custom_scan")),
        outdir=Path(str(raw.get("outdir", "outputs/automation_scans_custom"))),
        trials_per_point=int(raw.get("trials_per_point", 8)),
        metrics=tuple(raw.get("metrics", ["ber_mean", "ber_p90"])),
        axes=tuple(axes),
        seed=int(raw.get("seed", 20260410)),
        ber_threshold=float(raw.get("ber_threshold", 1e-6)),
        max_workers=int(raw.get("max_workers", 1)),
        resume=bool(raw.get("resume", True)),
        checkpoint_every=int(raw.get("checkpoint_every", 25)),
        retry_failed=int(raw.get("retry_failed", 0)),
        allow_resume_mismatch=bool(raw.get("allow_resume_mismatch", False)),
    )


def _float_or_int(v: float) -> int | float:
    if float(v).is_integer():
        return int(round(float(v)))
    return float(v)


def _apply_axis_to_cfg(cfg, axis_name: str, axis_value: float) -> None:
    if axis_name == "snr_db":
        return
    if not hasattr(cfg, axis_name):
        raise ValueError(f"Unsupported system axis '{axis_name}'.")
    setattr(cfg, axis_name, _float_or_int(axis_value))
    cfg._auto_derive_sampling()


def _point_key(axis_names: list[str], point: tuple[float, ...]) -> str:
    # Stable key for resume: keep enough precision to distinguish grid points.
    parts = []
    for n, v in zip(axis_names, point):
        parts.append(f"{n}={float(v):.12g}")
    return "|".join(parts)


def _state_path(outdir: Path, scan_name: str) -> Path:
    return outdir / f"{scan_name}_state.jsonl"


def _append_state_record(state_path: Path, rec: dict) -> None:
    """
    Append a single JSONL record and fsync.

    断点续跑以该 JSONL 为准：
      - 每个网格点完成后追加一行（ok/failed）
      - flush + fsync，最大化降低中断造成的数据丢失
      - 若末尾出现半行（崩溃中断），加载时会自动忽略无法解析的行
    """
    state_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with state_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _load_state_records(state_path: Path) -> list[dict]:
    if not state_path.exists():
        return []
    records: list[dict] = []
    with state_path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                records.append(json.loads(s))
            except Exception:
                # Ignore corrupted/partial line (likely last line after crash).
                continue
    return records


def _build_resume_index(
    records: list[dict],
    *,
    expected_trials: int,
) -> tuple[dict[str, dict], dict[str, int]]:
    """
    Returns:
        ok_latest: point_key -> record (status ok and trials_done==expected)
        fail_counts: point_key -> fail times (status failed)
    """
    ok_latest: dict[str, dict] = {}
    fail_counts: dict[str, int] = {}
    for r in records:
        k = str(r.get("point_key", ""))
        if not k:
            continue
        status = str(r.get("status", ""))
        if status == "failed":
            fail_counts[k] = int(fail_counts.get(k, 0) + 1)
            continue
        if status != "ok":
            continue
        if int(r.get("trials_done", 0)) != int(expected_trials):
            continue
        ok_latest[k] = r
    return ok_latest, fail_counts


def _write_csv_atomic(path: Path, header: list[str], rows: list[dict[str, float]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in rows:
            writer.writerow([f"{r[h]:.12g}" for h in header])
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _stable_u64_from_str(s: str) -> int:
    """
    Stable 64-bit hash (process-independent).

    注意:
        Python 内置 hash() 在不同进程/不同运行间可能变化（hash randomization），
        不能用于“断点续跑/并行”场景的可复现随机种子。
    """
    h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, byteorder="little", signed=False)


def _scan_fingerprint(cfg_scan: ScanConfig) -> str:
    """
    Fingerprint for resume safety.

    It is intentionally independent of outdir/scan_name, but tied to:
      - axes (names + exact values)
      - trials_per_point
      - seed
    """
    axes_payload = [
        {"name": a.name, "values": [float(x) for x in np.asarray(a.values, dtype=float).tolist()]}
        for a in cfg_scan.axes
    ]
    payload = {
        "axes": axes_payload,
        "trials_per_point": int(cfg_scan.trials_per_point),
        "seed": int(cfg_scan.seed),
    }
    s = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _get_meta_fingerprint(records: list[dict]) -> str | None:
    for r in records:
        if str(r.get("status", "")) == "meta" and "fingerprint" in r:
            return str(r.get("fingerprint"))
    return None


def _load_existing_points(result_csv: Path) -> set[str]:
    if not result_csv.exists():
        return set()
    done: set[str] = set()
    with result_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return set()
        axis_names = [h for h in header if h not in {"ber_mean", "ber_p90", "ber_min", "ber_max"}]
        axis_idx = [header.index(a) for a in axis_names]
        for row in reader:
            try:
                point = tuple(float(row[i]) for i in axis_idx)
            except Exception:
                continue
            done.add(_point_key(axis_names, point))
    return done


def _run_scan_point(
    axis_names: list[str],
    point: tuple[float, ...],
    *,
    trials_per_point: int,
    seed: int,
) -> dict[str, float]:
    cfg = build_default_config()
    for name, value in zip(axis_names, point):
        if name != "snr_db":
            _apply_axis_to_cfg(cfg, name, float(value))
    snr_db = float(point[axis_names.index("snr_db")]) if "snr_db" in axis_names else 6.0

    # Deterministic RNG per point (process-independent) to support resume + parallel.
    point_seed = int(seed + (_stable_u64_from_str(_point_key(axis_names, point)) % 1_000_000_000))
    rng = np.random.default_rng(point_seed)

    pn_order = int(np.ceil(np.log2(cfg.sf + 1)))
    pn = generate_m_sequence(order=pn_order).astype(np.int8)
    preamble_symbols_count = 32
    rng_pre = np.random.default_rng(point_seed + 999)
    preamble_bits = rng_pre.integers(0, 2, size=2 * preamble_symbols_count, dtype=np.int8)
    expected_preamble_symbols = bits_to_qpsk(preamble_bits)
    preamble_chips = dsss_spread(expected_preamble_symbols, pn_chips=pn, sf=cfg.sf).astype(np.complex64)
    data_syms_count = cfg.bits_per_frame // 2
    data_chips_len = int(data_syms_count * cfg.sf)

    bers = []
    for _ in range(trials_per_point):
        ber = _run_mcap_dsss_frame_once(
            cfg,
            snr_db=snr_db,
            rng=rng,
            pn=pn,
            preamble_chips=preamble_chips,
            expected_preamble_symbols=expected_preamble_symbols,
            data_chips_len=data_chips_len,
        )
        bers.append(ber)
    bers_arr = np.array(bers, dtype=float)

    row: dict[str, float] = {name: float(v) for name, v in zip(axis_names, point)}
    row["ber_mean"] = float(np.mean(bers_arr))
    row["ber_p90"] = float(np.percentile(bers_arr, 90))
    row["ber_min"] = float(np.min(bers_arr))
    row["ber_max"] = float(np.max(bers_arr))
    return row


def _append_rows(result_csv: Path, header: list[str], rows: list[dict[str, float]]) -> None:
    """
    Legacy CSV append helper (kept for backward use).

    注意:
        自定义多维扫描的断点续跑不再依赖该函数，而以 JSONL 状态文件为准。
    """
    write_header = not result_csv.exists()
    with result_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        for r in rows:
            writer.writerow([f"{r[h]:.12g}" for h in header])


def run_custom_scan(cfg_scan: ScanConfig) -> None:
    outdir = cfg_scan.outdir
    _ensure_outdir(outdir)
    result_csv = outdir / f"{cfg_scan.scan_name}_results.csv"
    state_path = _state_path(outdir, cfg_scan.scan_name)

    axis_names = [a.name for a in cfg_scan.axes]
    axis_values = [a.values for a in cfg_scan.axes]
    header = axis_names + ["ber_mean", "ber_p90", "ber_min", "ber_max"]

    records = _load_state_records(state_path) if cfg_scan.resume else []
    fp = _scan_fingerprint(cfg_scan)
    fp_existing = _get_meta_fingerprint(records)
    if records and fp_existing is not None and fp_existing != fp and not cfg_scan.allow_resume_mismatch:
        raise SystemExit(
            "[CustomScan] Resume fingerprint mismatch. "
            f"Existing={fp_existing[:8]}..., Current={fp[:8]}... . "
            "Use a new outdir/scan_name, delete the existing state file, "
            "or set allow_resume_mismatch=true in scan config (not recommended)."
        )
    if not fp_existing:
        _append_state_record(
            state_path,
            {
                "status": "meta",
                "fingerprint": fp,
                "scan_name": cfg_scan.scan_name,
                "trials_per_point": int(cfg_scan.trials_per_point),
                "seed": int(cfg_scan.seed),
                "axes": [{"name": a.name, "n": int(np.asarray(a.values).size)} for a in cfg_scan.axes],
            },
        )
        # Reload to include meta for any subsequent resume index build.
        records = _load_state_records(state_path)
    ok_latest, fail_counts = _build_resume_index(records, expected_trials=cfg_scan.trials_per_point)
    done = set(ok_latest.keys())

    all_points = list(product(*axis_values))
    todo_points: list[tuple[float, ...]] = []
    for p in all_points:
        k = _point_key(axis_names, p)
        if k in done:
            continue
        if cfg_scan.retry_failed > 0 and int(fail_counts.get(k, 0)) >= int(cfg_scan.retry_failed):
            continue
        todo_points.append(p)

    print(
        f"[CustomScan] Total points={len(all_points)}, remaining={len(todo_points)}, "
        f"resume={cfg_scan.resume}, max_workers={cfg_scan.max_workers}, state={state_path.name}"
    )

    pending_rows: list[dict[str, float]] = []

    max_workers = max(int(cfg_scan.max_workers), 1)
    if max_workers == 1:
        for i, point in enumerate(todo_points, start=1):
            point_key = _point_key(axis_names, point)
            try:
                row = _run_scan_point(
                    axis_names,
                    point,
                    trials_per_point=cfg_scan.trials_per_point,
                    seed=cfg_scan.seed,
                )
                pending_rows.append(row)
                _append_state_record(
                    state_path,
                    {
                        "status": "ok",
                        "point_key": point_key,
                        "trials_done": int(cfg_scan.trials_per_point),
                        "seed": int(cfg_scan.seed),
                        **{k: float(row[k]) for k in axis_names},
                        "ber_mean": float(row["ber_mean"]),
                        "ber_p90": float(row["ber_p90"]),
                        "ber_min": float(row["ber_min"]),
                        "ber_max": float(row["ber_max"]),
                    },
                )
            except Exception as e:
                _append_state_record(
                    state_path,
                    {
                        "status": "failed",
                        "point_key": point_key,
                        "seed": int(cfg_scan.seed),
                        "error": repr(e),
                    },
                )
                continue
            print(
                "[CustomScan] "
                + ", ".join(f"{k}={row[k]:.4g}" for k in axis_names)
                + f" -> BER_mean={row['ber_mean']:.3e}"
            )
            if cfg_scan.checkpoint_every > 0 and (i % cfg_scan.checkpoint_every == 0):
                # Export current OK rows from state + in-memory buffer.
                export_rows = [{h: float(ok_latest[k][h]) for h in header} for k in ok_latest] + [
                    {h: float(r[h]) for h in header} for r in pending_rows
                ]
                _write_csv_atomic(result_csv, header, export_rows)
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(
                    _run_scan_point,
                    axis_names,
                    point,
                    trials_per_point=cfg_scan.trials_per_point,
                    seed=cfg_scan.seed,
                ): point
                for point in todo_points
            }
            i = 0
            for fut in as_completed(futures):
                point = futures[fut]
                point_key = _point_key(axis_names, point)
                i += 1
                try:
                    row = fut.result()
                    pending_rows.append(row)
                    _append_state_record(
                        state_path,
                        {
                            "status": "ok",
                            "point_key": point_key,
                            "trials_done": int(cfg_scan.trials_per_point),
                            "seed": int(cfg_scan.seed),
                            **{k: float(row[k]) for k in axis_names},
                            "ber_mean": float(row["ber_mean"]),
                            "ber_p90": float(row["ber_p90"]),
                            "ber_min": float(row["ber_min"]),
                            "ber_max": float(row["ber_max"]),
                        },
                    )
                    print(
                        "[CustomScan] "
                        + ", ".join(f"{k}={row[k]:.4g}" for k in axis_names)
                        + f" -> BER_mean={row['ber_mean']:.3e}"
                    )
                except Exception as e:
                    _append_state_record(
                        state_path,
                        {
                            "status": "failed",
                            "point_key": point_key,
                            "seed": int(cfg_scan.seed),
                            "error": repr(e),
                        },
                    )
                if cfg_scan.checkpoint_every > 0 and (i % cfg_scan.checkpoint_every == 0):
                    export_rows = [{h: float(ok_latest[k][h]) for h in header} for k in ok_latest] + [
                        {h: float(r[h]) for h in header} for r in pending_rows
                    ]
                    _write_csv_atomic(result_csv, header, export_rows)

    # Final export from state (authoritative).
    records_final = _load_state_records(state_path)
    ok_latest_final, _ = _build_resume_index(records_final, expected_trials=cfg_scan.trials_per_point)
    export_rows = [{h: float(ok_latest_final[k][h]) for h in header} for k in sorted(ok_latest_final.keys())]
    _write_csv_atomic(result_csv, header, export_rows)

    # Read all rows back for plotting (includes resumed points).
    rows: list[dict[str, float]] = []
    with result_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append({k: float(v) for k, v in r.items()})

    if len(axis_names) == 1 and rows:
        x_name = axis_names[0]
        x = np.array([r[x_name] for r in rows], dtype=float)
        y = np.array([r["ber_mean"] for r in rows], dtype=float)
        order = np.argsort(x)
        plt.figure(figsize=(7.2, 4.6))
        plt.semilogy(x[order], np.maximum(y[order], 1e-12), "o-", lw=1.2)
        plt.axhline(cfg_scan.ber_threshold, color="k", lw=1.0, ls="--", label=f"BER={cfg_scan.ber_threshold:.0e}")
        plt.xlabel(x_name)
        plt.ylabel("BER mean")
        plt.title(f"{cfg_scan.scan_name}: BER vs {x_name}")
        plt.grid(True, which="both", ls="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"{cfg_scan.scan_name}_1d.png", dpi=170)
    elif len(axis_names) == 2 and rows:
        ax0, ax1 = axis_names
        v0 = np.unique([r[ax0] for r in rows])
        v1 = np.unique([r[ax1] for r in rows])
        z = np.full((v0.size, v1.size), np.nan, dtype=float)
        idx0 = {v: i for i, v in enumerate(v0)}
        idx1 = {v: i for i, v in enumerate(v1)}
        for r in rows:
            z[idx0[r[ax0]], idx1[r[ax1]]] = r["ber_mean"]
        plt.figure(figsize=(7.2, 5.2))
        im = plt.imshow(np.log10(np.maximum(z, 1e-12)), aspect="auto", origin="lower")
        plt.colorbar(im, label="log10(BER mean)")
        plt.xticks(range(v1.size), [f"{v:.2g}" for v in v1], rotation=45)
        plt.yticks(range(v0.size), [f"{v:.2g}" for v in v0])
        plt.xlabel(ax1)
        plt.ylabel(ax0)
        plt.title(f"{cfg_scan.scan_name}: 2D BER heatmap")
        plt.tight_layout()
        plt.savefig(outdir / f"{cfg_scan.scan_name}_2d_heatmap.png", dpi=170)
    elif len(axis_names) >= 3 and rows:
        ax0, ax1, ax2 = axis_names[:3]
        v2 = np.unique([r[ax2] for r in rows])
        for fixed in v2:
            sub = [r for r in rows if np.isclose(r[ax2], fixed)]
            v0 = np.unique([r[ax0] for r in sub])
            v1 = np.unique([r[ax1] for r in sub])
            z = np.full((v0.size, v1.size), np.nan, dtype=float)
            idx0 = {v: i for i, v in enumerate(v0)}
            idx1 = {v: i for i, v in enumerate(v1)}
            for r in sub:
                z[idx0[r[ax0]], idx1[r[ax1]]] = r["ber_mean"]
            plt.figure(figsize=(7.2, 5.2))
            im = plt.imshow(np.log10(np.maximum(z, 1e-12)), aspect="auto", origin="lower")
            plt.colorbar(im, label="log10(BER mean)")
            plt.xticks(range(v1.size), [f"{v:.2g}" for v in v1], rotation=45)
            plt.yticks(range(v0.size), [f"{v:.2g}" for v in v0])
            plt.xlabel(ax1)
            plt.ylabel(ax0)
            plt.title(f"{cfg_scan.scan_name}: {ax2}={fixed:.3g}")
            plt.tight_layout()
            plt.savefig(outdir / f"{cfg_scan.scan_name}_slice_{ax2}_{fixed:.3g}.png", dpi=170)

    print(f"[CustomScan] Saved: {result_csv}")


def task2_cn2_vs_ber(outdir: Path, cfg2: Task2Config, seed: int = 20260404) -> None:
    """
    扫描Cn2（10倍步长），观测BER与Cn2关系，标注门限与湍流参考线。
    """
    base_cfg = build_default_config()
    rng = np.random.default_rng(seed)
    # 更聚焦的扫描范围：[1e-15, 1e-13]，对应弱~中等湍流区间，避免落入模型失效的强湍流段。
    # 在对数轴上采用更小步长，这里取 25 个点，以兼顾分辨率与计算量。
    cn2_grid = np.logspace(-15, -13, 25, dtype=float)
    ber_mean = np.zeros_like(cn2_grid)

    # Fixed preamble for sync + equalization
    pn_order = int(np.ceil(np.log2(base_cfg.sf + 1)))
    pn = generate_m_sequence(order=pn_order).astype(np.int8)
    preamble_symbols_count = 32
    rng_pre = np.random.default_rng(seed + 999)
    preamble_bits = rng_pre.integers(0, 2, size=2 * preamble_symbols_count, dtype=np.int8)
    expected_preamble_symbols = bits_to_qpsk(preamble_bits)
    preamble_chips = dsss_spread(expected_preamble_symbols, pn_chips=pn, sf=base_cfg.sf).astype(np.complex64)
    data_syms_count = base_cfg.bits_per_frame // 2
    data_chips_len = int(data_syms_count * base_cfg.sf)

    for i, cn2 in enumerate(cn2_grid):
        base_cfg.cn2 = float(cn2)
        bers = []
        for t in range(cfg2.trials_per_cn2):
            try:
                ber = _run_mcap_dsss_frame_once(
                    base_cfg,
                    snr_db=cfg2.snr_db,
                    rng=rng,
                    pn=pn,
                    preamble_chips=preamble_chips,
                    expected_preamble_symbols=expected_preamble_symbols,
                    data_chips_len=data_chips_len,
                )
            except Exception:
                ber = float("nan")
            bers.append(ber)
        ber_mean[i] = float(np.nanmean(bers))
        print(f"[Task2] Cn2={cn2:.1e} -> BER_mean={ber_mean[i]:.3e}")

    # find threshold crossing (first cn2 where ber exceeds threshold)
    thr = cfg2.ber_threshold
    idx = np.where(ber_mean > thr)[0]
    cn2_thr = None
    if idx.size > 0:
        k = int(idx[0])
        if k == 0:
            cn2_thr = float(cn2_grid[0])
        else:
            x0, x1 = np.log10(cn2_grid[k - 1]), np.log10(cn2_grid[k])
            y0, y1 = np.log10(max(ber_mean[k - 1], 1e-15)), np.log10(max(ber_mean[k], 1e-15))
            yt = np.log10(thr)
            frac = (yt - y0) / (y1 - y0 + 1e-12)
            cn2_thr = float(10 ** (x0 + np.clip(frac, 0.0, 1.0) * (x1 - x0)))

    with (outdir / "task2_cn2_ber.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cn2", "ber_mean"])
        for c, b in zip(cn2_grid, ber_mean):
            w.writerow([f"{c:.6e}", f"{b:.6e}"])

    plt.figure(figsize=(7.2, 4.6))
    plt.loglog(cn2_grid, np.maximum(ber_mean, 1e-12), "o-", label=f"BER mean (SNR={cfg2.snr_db:.1f} dB)")
    plt.axhline(thr, color="k", lw=1.2, ls="--", label=f"BER threshold {thr:.0e}")
    if cn2_thr is not None:
        plt.axvline(cn2_thr, color="k", lw=1.2, ls="--")
        plt.text(cn2_thr, thr * 1.4, f"Cn2@thr≈{cn2_thr:.1e}", rotation=90, va="bottom", ha="right")

    ref_labels = ["Weak", "Moderate", "Strong"]
    for ref, lab in zip(cfg2.turbulence_refs, ref_labels):
        plt.axvline(ref, color="gray", lw=1.0, ls="--")
        plt.text(ref, 1e-2, lab, rotation=90, va="bottom", ha="right", color="gray")

    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.xlabel(r"Turbulence strength $C_n^2$")
    plt.ylabel("BER")
    plt.title("Task 2: BER vs $C_n^2$ (m-CAP + DSSS + FSO)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "task2_cn2_vs_ber.png", dpi=170)

    print(f"[Task2] Saved: task2_cn2_vs_ber.png + CSV. Threshold Cn2={cn2_thr}")


def _snr_at_ber(snr_db: np.ndarray, ber: np.ndarray, target: float) -> float | None:
    idx = np.where(ber <= target)[0]
    if idx.size == 0:
        return None
    k = int(idx[0])
    if k == 0:
        return float(snr_db[0])
    # interpolate linearly in BER (not log) for robustness near target
    x0, x1 = float(snr_db[k - 1]), float(snr_db[k])
    y0, y1 = float(ber[k - 1]), float(ber[k])
    frac = (target - y0) / (y1 - y0 + 1e-15)
    return float(x0 + np.clip(frac, 0.0, 1.0) * (x1 - x0))


def task3_snr_sf_gain(outdir: Path, cfg3: Task3Config, seed: int = 20260405) -> None:
    """
    对三个SF分别扫SNR，输出BER曲线，并估计扩频增益（相对SNR门限水平移）。
    """
    base_cfg = build_default_config()
    rng = np.random.default_rng(seed)
    snr_grid = np.arange(cfg3.snr_start_db, cfg3.snr_end_db + 1, cfg3.snr_step_db, dtype=float)

    results: dict[int, np.ndarray] = {}
    snr_at_target: dict[int, float | None] = {}

    max_sf = int(max(cfg3.sf_values))
    pn_order = int(np.ceil(np.log2(max_sf + 1)))
    pn = generate_m_sequence(order=pn_order)

    for sf in cfg3.sf_values:
        cfg = base_cfg
        cfg.sf = int(sf)
        cfg.bits_per_frame = int(cfg3.bits_per_frame)
        cfg._auto_derive_sampling()

        bits_tx = rng.integers(0, 2, size=cfg.bits_per_frame, dtype=np.int8)
        syms = bits_to_qpsk(bits_tx)
        chips = dsss_spread(syms, pn_chips=pn, sf=cfg.sf)

        ber = np.zeros_like(snr_grid)
        for i, snr_db in enumerate(snr_grid):
            rx = add_awgn(chips, snr_db=float(snr_db), rng=rng)
            rec_sym = dsss_despread(rx, pn=pn, sf=cfg.sf)
            bits_rx = qpsk_hard_demod(rec_sym)
            n = min(bits_rx.size, bits_tx.size)
            ber[i] = np.mean(bits_rx[:n] != bits_tx[:n])

        results[sf] = ber
        snr_at_target[sf] = _snr_at_ber(snr_grid, ber, target=cfg3.gain_ber_target)
        print(f"[Task3] SF={sf} -> SNR@BER{cfg3.gain_ber_target:.0e} = {snr_at_target[sf]}")

    # gain analysis (relative to smallest SF)
    ref_sf = int(cfg3.sf_values[0])
    ref_snr = snr_at_target.get(ref_sf)
    gains = {}
    if ref_snr is not None:
        for sf in cfg3.sf_values[1:]:
            if snr_at_target[sf] is not None:
                gains[sf] = float(ref_snr - snr_at_target[sf])

    with (outdir / "task3_sf_snr_ber.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["snr_db"] + [f"ber_sf_{sf}" for sf in cfg3.sf_values]
        w.writerow(header)
        for i, snr in enumerate(snr_grid):
            w.writerow([f"{snr:.1f}"] + [f"{results[sf][i]:.6e}" for sf in cfg3.sf_values])

    plt.figure(figsize=(7.2, 4.8))
    for sf in cfg3.sf_values:
        plt.semilogy(snr_grid, np.maximum(results[sf], 1e-8), lw=1.2, label=f"SF={sf}")
    plt.axhline(cfg3.gain_ber_target, color="k", ls="--", lw=1.0, label=f"BER={cfg3.gain_ber_target:.0e}")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.xlabel("SNR (dB)")
    plt.ylabel("BER")
    plt.title("Task 3: BER vs SNR for Different SF (QPSK-DSSS, AWGN)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "task3_ber_vs_snr_sf.png", dpi=170)

    # write gain summary
    with (outdir / "task3_spreading_gain_summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"Target BER: {cfg3.gain_ber_target:.0e}\n")
        f.write(f"Reference SF: {ref_sf}\n")
        f.write("SNR@target:\n")
        for sf in cfg3.sf_values:
            f.write(f"  SF={sf}: {snr_at_target[sf]}\n")
        if gains:
            f.write("Estimated processing gain vs reference (dB):\n")
            for sf, g in gains.items():
                f.write(f"  SF={sf}: {g:.3f} dB\n")
            f.write(f"Average gain over larger SFs: {np.mean(list(gains.values())):.3f} dB\n")

    print(f"[Task3] Saved: task3_ber_vs_snr_sf.png + CSV + gain summary")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Automation scans for FSO O-ISAC experiments.")
    p.add_argument("--outdir", type=str, default="outputs/automation_scans", help="Output directory.")
    p.add_argument("--task", type=str, default="all", choices=["1", "2", "3", "all"], help="Which task to run.")
    p.add_argument(
        "--scan-config",
        type=str,
        default=None,
        help="Path to JSON config for custom multi-dimensional scan.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume custom scan by skipping points already in <scan_name>_results.csv.",
    )
    p.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Override max workers for custom scan parallelism.",
    )
    p.add_argument("--no-show", action="store_true", help="Do not show plots interactively.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    _ensure_outdir(outdir)
    if args.no_show:
        plt.switch_backend("Agg")

    if args.scan_config is not None:
        cfg_scan = load_scan_config(Path(args.scan_config))
        if args.max_workers is not None:
            cfg_scan = ScanConfig(
                scan_name=cfg_scan.scan_name,
                outdir=cfg_scan.outdir,
                trials_per_point=cfg_scan.trials_per_point,
                metrics=cfg_scan.metrics,
                axes=cfg_scan.axes,
                seed=cfg_scan.seed,
                ber_threshold=cfg_scan.ber_threshold,
                max_workers=int(args.max_workers),
                resume=bool(cfg_scan.resume),
                checkpoint_every=cfg_scan.checkpoint_every,
            )
        if args.resume:
            cfg_scan = ScanConfig(
                scan_name=cfg_scan.scan_name,
                outdir=cfg_scan.outdir,
                trials_per_point=cfg_scan.trials_per_point,
                metrics=cfg_scan.metrics,
                axes=cfg_scan.axes,
                seed=cfg_scan.seed,
                ber_threshold=cfg_scan.ber_threshold,
                max_workers=cfg_scan.max_workers,
                resume=True,
                checkpoint_every=cfg_scan.checkpoint_every,
            )
        run_custom_scan(cfg_scan)
        return

    if args.task in {"1", "all"}:
        task1_distance_ranging(outdir, Task1Config())
    if args.task in {"2", "all"}:
        task2_cn2_vs_ber(outdir, Task2Config())
    if args.task in {"3", "all"}:
        task3_snr_sf_gain(outdir, Task3Config())


if __name__ == "__main__":
    main()


from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.settings import build_default_config
from src.transmitter.dsss import generate_m_sequence
from src.transmitter.dsss import bits_to_qpsk, dsss_spread
from src.transmitter.mcap import mcap_modulate_subbands


def _papr_db(x: np.ndarray) -> tuple[float, float, float]:
    """
    PAPR 定义:
        PAPR = peak_power / mean_power
        PAPR_dB = 10 * log10(PAPR)
    """
    p = np.abs(x) ** 2
    mean_p = float(np.mean(p) + 1e-30)
    peak_p = float(np.max(p))
    papr = peak_p / mean_p
    return float(10.0 * np.log10(papr + 1e-30)), mean_p, peak_p


def _estimate_bandwidth_hz(
    f_hz: np.ndarray,
    p_norm: np.ndarray,
    fc_hz: float,
    half_level: float = 0.5,
    window_factor: float = 3.0,
) -> float:
    """
    用 -3dB 准则(相对峰值 0.5)估计带宽。

    Args:
        f_hz: 频率轴(FFT shift 后)，单位 Hz
        p_norm: 归一化功率(除以峰值)，范围 [0, 1]
        fc_hz: 子带中心频率(取正频)
        half_level: -3dB 对应阈值 = 0.5
        window_factor: 频域搜索窗口 = window_factor * (采样率/(sps*SF*subbands)) 近似估计的子带符号带宽
    """
    df = float(np.mean(np.diff(f_hz)))
    if not np.isfinite(df) or df == 0.0:
        return float("nan")

    span = window_factor * abs(fc_hz) * 0.05 if fc_hz > 0 else window_factor * abs(df) * 10.0
    mask = (f_hz >= (fc_hz - span)) & (f_hz <= (fc_hz + span))
    if not np.any(mask):
        return float("nan")

    idx = np.where(mask & (p_norm >= half_level))[0]
    if idx.size < 2:
        return float("nan")

    f_min = float(np.min(f_hz[idx]))
    f_max = float(np.max(f_hz[idx]))
    return max(f_max - f_min, 0.0)


def measure(
    outdir: Path,
    seed: int,
    chips_len: int,
    num_subbands: int,
    alpha: float,
    span_symbols: int,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = build_default_config()

    fs_hz = float(cfg.fs_hz)
    sps = int(cfg.samples_per_symbol)
    sf = int(cfg.sf)

    rng = np.random.default_rng(seed)
    # PN 生成长度需 >= SF；这里用最小能覆盖 SF 的 order
    pn_order = int(np.ceil(np.log2(sf + 1)))
    pn = generate_m_sequence(order=pn_order)
    bits = rng.integers(0, 2, size=(2 * (chips_len // sf)), dtype=np.int8)
    qpsk = bits_to_qpsk(bits)
    chips = dsss_spread(qpsk, pn_chips=pn, sf=sf)
    chips = chips[:chips_len].astype(np.complex64)

    tx, bands = mcap_modulate_subbands(
        chips=chips,
        num_subbands=num_subbands,
        sps=sps,
        alpha=alpha,
        span_symbols=span_symbols,
    )

    centers = np.array(
        [(k + 0.5) / (2.0 * num_subbands) * fs_hz for k in range(num_subbands)],
        dtype=float,
    )
    spacing = float(centers[1] - centers[0]) if num_subbands > 1 else float("nan")

    # 时域 PAPR（每个子带分别计算）
    papr_rows = []
    for k in range(num_subbands):
        papr_db, mean_p, peak_p = _papr_db(bands[k])
        papr_rows.append(
            {
                "band_idx": k,
                "center_freq_hz": float(centers[k]),
                "center_freq_thz": float(centers[k] / 1e12),
                "mean_power": mean_p,
                "peak_power": peak_p,
                "PAPR_db": papr_db,
            }
        )

    # 频域 -3dB 带宽：对每个子带计算 PSD，并以中心频率为基准估计
    n = bands.shape[1]
    f = np.fft.fftshift(np.fft.fftfreq(n, d=1.0 / fs_hz))
    plt.figure(figsize=(9.0, 5.0))
    for k in range(num_subbands):
        b = bands[k].astype(float)  # 实信号
        w = np.hanning(n)
        B = np.fft.fftshift(np.fft.fft(b * w))
        p = (np.abs(B) ** 2) / np.sum(w**2)
        p_norm = p / (np.max(p) + 1e-30)
        bw = _estimate_bandwidth_hz(f_hz=f, p_norm=p_norm, fc_hz=float(centers[k]))
        papr_rows[k]["bandwidth_hz_minus3db"] = bw

        p_db = 10.0 * np.log10(p_norm + 1e-30)
        plt.plot(f / 1e9, p_db, label=f"band {k}")

    plt.axvline(centers[0] / 1e9, color="k", ls="--", lw=1.0, alpha=0.6)
    plt.grid(True, ls="--", alpha=0.4)
    plt.xlabel("Frequency (GHz)")
    plt.ylabel("Normalized PSD (dB)")
    plt.title(f"m-CAP Subband PSD (Fs={fs_hz/1e9:.2f} GHz)")
    plt.legend(ncols=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(outdir / "mcap_subbands_psd.png", dpi=160)

    # 导出 CSV
    csv_path = outdir / "mcap_subband_metrics.csv"
    with csv_path.open("w", encoding="utf-8") as f_csv:
        cols = list(papr_rows[0].keys())
        f_csv.write(",".join(cols) + "\n")
        for row in papr_rows:
            f_csv.write(",".join(str(row[c]) for c in cols) + "\n")

    # 导出摘要文本：带间间隔等
    summary_path = outdir / "mcap_subband_summary.txt"
    with summary_path.open("w", encoding="utf-8") as f_txt:
        f_txt.write(f"Fs_hz={fs_hz:.6e}\n")
        f_txt.write(
            f"SF={sf}, sps={sps}, num_subbands={num_subbands}, alpha={alpha}, span_symbols={span_symbols}\n"
        )
        f_txt.write(f"Subband centers (Hz): {centers.tolist()}\n")
        f_txt.write(f"Subband spacing (center-center, Hz): {spacing:.6e}\n")
        f_txt.write("Notes:\n")
        f_txt.write("- PAPR_db computed per-band in time domain.\n")
        f_txt.write("- Bandwidth computed as -3dB width around each band center in PSD.\n")

    print(f"Saved: {outdir / 'mcap_subbands_psd.png'}")
    print(f"Saved: {outdir / 'mcap_subband_metrics.csv'}")
    print(f"Saved: {outdir / 'mcap_subband_summary.txt'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Measure m-CAP subband PAPR/dynamic range & -3dB bandwidth.")
    p.add_argument("--outdir", type=str, default="outputs/mcap_measurements")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--chips-len", type=int, default=16384)
    p.add_argument("--num-subbands", type=int, default=4)
    p.add_argument("--alpha", type=float, default=0.2, help="SRRC rolloff alpha")
    p.add_argument("--span-symbols", type=int, default=8)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    measure(
        outdir=Path(args.outdir),
        seed=int(args.seed),
        chips_len=int(args.chips_len),
        num_subbands=int(args.num_subbands),
        alpha=float(args.alpha),
        span_symbols=int(args.span_symbols),
    )


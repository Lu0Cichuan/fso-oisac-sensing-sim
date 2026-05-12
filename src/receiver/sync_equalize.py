from __future__ import annotations

import numpy as np

from src.receiver.demod import dsss_despread
from src.receiver.mcap import mcap_demodulate_to_chips


def _ls_block_gain(y: np.ndarray, x: np.ndarray, eps: float) -> complex:
    """Least-squares complex gain estimate: y ≈ g * x."""
    denom = float(np.sum(np.abs(x) ** 2) + eps)
    return complex(np.sum(y * np.conj(x)) / denom)


def _effective_gain_clip(g_hat: complex, *, g_min: float, g_max: float, eps: float) -> complex:
    """Clip |g_hat| into [g_min, g_max] to limit noise enhancement in deep fades."""
    g_abs = abs(g_hat)
    if g_abs < g_min:
        scale = g_min / (g_abs + eps)
    elif g_abs > g_max:
        scale = g_max / (g_abs + eps)
    else:
        scale = 1.0
    return complex(g_hat * scale)


def _effective_gain_mmse(g_hat: complex, y: np.ndarray, x: np.ndarray, eps: float) -> complex:
    """
    MMSE-like block equalizer mapped to the existing interface.

    Model:
        y = h x + n

    MMSE equalizer:
        w = h* / (|h|^2 + lambda),   x_hat = w y

    Our downstream uses:
        x_hat = y / g_eff  ->  g_eff = 1 / w

    lambda is estimated from preamble residual: lambda ~= E[|y-hx|^2] / E[|x|^2].
    """
    pre_fit = g_hat * x
    residual = y - pre_fit
    lambda_mmse = float(np.mean(np.abs(residual) ** 2) / (np.mean(np.abs(x) ** 2) + eps))
    w_mmse = np.conj(g_hat) / (abs(g_hat) ** 2 + lambda_mmse + eps)
    return complex(1.0 / (w_mmse + eps))


def sync_and_equalize_mcap_dsss(
    rx_waveform: np.ndarray,
    preamble_chips: np.ndarray,
    expected_preamble_symbols: np.ndarray,
    pn: np.ndarray,
    *,
    total_chips: int,
    num_subbands: int,
    sps: int,
    alpha: float,
    span_symbols: int,
    sf: int,
    search_timing_phase: bool = True,
    timing_phase_candidates: np.ndarray | None = None,
    equalizer_mode: str = "clip",
    eps: float = 1e-12,
    chip_offset_search_max: int = 64,
) -> tuple[int, int, complex, np.ndarray, np.ndarray, np.ndarray]:
    """
    在 m-CAP->DSSS 接收链路中完成:
      1) 同步（芯片级相关峰 + 抽样相位搜索）
      2) 前导复增益均衡（块级 LS）

    Args:
        rx_waveform: 接收实信号波形
        preamble_chips: 已知前导芯片序列（长度=pre_len）
        expected_preamble_symbols: 前导解扩后的期望 QPSK 符号（长度=pre_syms）
        pn: PN 序列（至少 >= sf）
        total_chips: 帧总芯片长度（preamble + data）
        num_subbands/sps/alpha/span_symbols: m-CAP 解调参数
        sf: 扩频因子
        search_timing_phase: 是否搜索 0..sps-1 的抽样相位
        equalizer_mode: 均衡模式, "clip" 或 "mmse"

    Returns:
        timing_phase_best: 最优抽样相位
        chip_offset_best: 最优芯片起点偏移（使得 preamble_chips 对齐）
        g_hat: 估计的复增益（用于均衡 data）
        preamble_symbols_rx: 接收到的前导解扩符号
        preamble_symbols_rx_eq: 均衡后的前导符号（调试用）
        chips_rx_best: 最优抽样相位下的完整接收芯片流
    """
    pre_len = int(preamble_chips.size)
    if expected_preamble_symbols.size * sf != pre_len:
        raise ValueError("Expected_preamble_symbols length must satisfy preamble_chips_len = sf * n_symbols.")

    if timing_phase_candidates is None:
        samples_per_chip_subband = int(sps * num_subbands)
        timing_phase_candidates = (
            np.arange(0, samples_per_chip_subband, sps, dtype=int)
            if search_timing_phase
            else np.array([0], dtype=int)
        )
    else:
        timing_phase_candidates = np.array(timing_phase_candidates, dtype=int)

    # best = (mse_metric, timing_phase, chip_offset, g_eff, pre_syms_rx, chips_rx)
    best = None
    pn = pn[:sf]

    for timing_phase in timing_phase_candidates:
        chips_rx = mcap_demodulate_to_chips(
            rx_waveform=rx_waveform,
            total_chips=total_chips,
            num_subbands=num_subbands,
            sps=sps,
            alpha=alpha,
            span_symbols=span_symbols,
            timing_phase=int(timing_phase),
        )

        x = expected_preamble_symbols

        chip_offset_max = int(min(chip_offset_search_max, max(total_chips - pre_len, 0)))
        cand_offsets = np.arange(chip_offset_max + 1, dtype=int)

        for chip_offset in cand_offsets:
            pre_chips_aligned = chips_rx[chip_offset : chip_offset + pre_len]
            pre_syms_rx = dsss_despread(pre_chips_aligned, pn=pn, sf=sf)
            g_hat = _ls_block_gain(pre_syms_rx, x, eps=eps)

            if equalizer_mode == "none":
                g_eff = 1.0 + 0j
            elif equalizer_mode == "mmse":
                g_eff = _effective_gain_mmse(g_hat, y=pre_syms_rx, x=x, eps=eps)
            elif equalizer_mode == "clip":
                g_eff = _effective_gain_clip(g_hat, g_min=0.1, g_max=10.0, eps=eps)
            else:
                raise ValueError("equalizer_mode must be 'none', 'clip', or 'mmse'")

            # Choose offset/timing_phase that makes equalized preamble closest to expectation.
            pre_syms_rx_eq = pre_syms_rx / (g_eff if abs(g_eff) > eps else 1.0 + 0j)
            mse = float(np.mean(np.abs(pre_syms_rx_eq - x) ** 2))

            if best is None or mse < best[0]:
                best = (mse, int(timing_phase), chip_offset, g_eff, pre_syms_rx, chips_rx)

    assert best is not None
    _, timing_phase_best, chip_offset_best, g_hat, pre_syms_rx, chips_rx_best = best
    pre_syms_rx_eq = pre_syms_rx / (g_hat if abs(g_hat) > eps else 1.0 + 0j)
    return timing_phase_best, chip_offset_best, g_hat, pre_syms_rx, pre_syms_rx_eq, chips_rx_best


def extract_and_equalize_data_chips(
    chips_rx: np.ndarray,
    *,
    chip_offset: int,
    preamble_len: int,
    data_len: int,
    g_hat: complex,
) -> np.ndarray:
    data_chips = chips_rx[chip_offset + preamble_len : chip_offset + preamble_len + data_len]
    if abs(g_hat) < 1e-12:
        return data_chips
    return data_chips / g_hat


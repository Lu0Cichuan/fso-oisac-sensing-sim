from __future__ import annotations

import numpy as np

from src.channel.turbulence import gamma_gamma_params
from src.sensing.estimators import EPS, scintillation_index, theoretical_scintillation_index


def estimate_sigma_i2_uncertainty(
    intensity: np.ndarray,
    *,
    n_blocks: int = 20,
) -> tuple[float, float]:
    """
    使用分块估计得到闪烁指数 sigma_I^2 的均值与离散度。

    数学依据（直观版）:
        sigma_I^2 本质上由样本均值/方差估计得到；有限样本会引入随机误差。
        将强度序列分成若干相互独立/近似独立的块，并对每个块各自计算 sigma_I^2，
        这些块间的波动近似表示估计的不确定度。

    Args:
        intensity (np.ndarray): 光强序列（非负标量数组）。
        n_blocks (int): 分块数量。块数越大，每块越短，但 std 估计会更稳健/更“响应噪声”。

    Returns:
        (sigma_i2_mean, sigma_i2_std): 分块 sigma_I^2 的均值和标准差（ddof=1）。
    """
    intensity = np.asarray(intensity, dtype=float).ravel()
    if intensity.size < n_blocks * 2:
        raise ValueError(f"intensity.size={intensity.size} too small for n_blocks={n_blocks}")

    block_size = intensity.size // n_blocks
    intensity = intensity[: block_size * n_blocks]
    blocks = intensity.reshape(n_blocks, block_size)

    # 这里使用与原 scintillation_index 相同的定义：
    # sigma_I^2 = var(I) / (mean(I)^2)
    m = blocks.mean(axis=1)
    v = blocks.var(axis=1)
    sigma = v / (m**2 + EPS)

    sigma_mean = float(np.mean(sigma))
    sigma_std = float(np.std(sigma, ddof=1)) if n_blocks > 1 else 0.0
    return sigma_mean, sigma_std


def precompute_sigma_pred_grid(
    cn2_grid: np.ndarray,
    *,
    wavelength_m: float,
    distance_m: float,
) -> np.ndarray:
    """
    预计算 sigma_pred(cn2) = E[sigma_I^2]（理论值）用于加速后续反演。
    """
    cn2_grid = np.asarray(cn2_grid, dtype=float)
    sigma_pred = np.zeros_like(cn2_grid, dtype=float)
    for i, cn2 in enumerate(cn2_grid):
        alpha, beta = gamma_gamma_params(cn2=float(cn2), wavelength_m=wavelength_m, distance_m=distance_m)
        sigma_pred[i] = theoretical_scintillation_index(alpha, beta)
    return sigma_pred


def estimate_cn2_from_scintillation_with_uncertainty(
    *,
    sigma_i2_measured: float,
    sigma_i2_std: float,
    wavelength_m: float,
    distance_m: float,
    cn2_grid: np.ndarray | None = None,
    sigma_std_floor: float = 1e-12,
) -> float:
    """
    用不确定度加权的准则进行 Cn2 反演。

    反演准则（可解释且与最小化似然一致的常用形式）:
        score(cn2) = |sigma_pred(cn2) - sigma_i2_measured| / max(sigma_i2_std, floor)

    若我们近似把 (sigma_i2_measured - sigma_pred) 视为“高斯噪声”，
    则最大似然等价于最小化 |residual|/std（或 residual^2/std^2）。
    """
    if cn2_grid is None:
        cn2_grid = np.logspace(-17, -12, 400)

    sigma_std = max(float(sigma_i2_std), float(sigma_std_floor))
    sigma_pred = precompute_sigma_pred_grid(
        cn2_grid=cn2_grid,
        wavelength_m=wavelength_m,
        distance_m=distance_m,
    )

    residual = np.abs(sigma_pred - float(sigma_i2_measured))
    best_idx = int(np.argmin(residual / sigma_std))
    return float(cn2_grid[best_idx])


def estimate_cn2_from_scintillation_with_continuity_prior(
    *,
    cn2_grid: np.ndarray,
    sigma_pred: np.ndarray,
    sigma_i2_measured: float,
    sigma_i2_std: float,
    prev_log10_cn2: float | None,
    tau_log10: float = 0.35,
    sigma_std_floor: float = 1e-12,
) -> float:
    """
    在多分支反演时加入“连续性先验”的 MAP 选择准则（稳定分支选择）。

    理论解释（简化版）:
        当 sigma_pred(cn2) 非单调时，给定观测 sigma_i2_measured 可能对应多个 cn2。
        此时仅用“最接近观测的残差”会在噪声/离散网格下跳分支。
        引入连续性先验可视为正则化/贝叶斯先验：
            log10(cn2_t) ~ N(log10(cn2_{t-1}), tau_log10^2)
        总代价：
            cost = (residual / sigma_std)^2 + ((log10(cn2) - prev_log10_cn2) / tau_log10)^2
        取 cost 最小者作为 MAP 解。
    """
    cn2_grid = np.asarray(cn2_grid, dtype=float)
    sigma_pred = np.asarray(sigma_pred, dtype=float)
    if cn2_grid.shape != sigma_pred.shape:
        raise ValueError("cn2_grid and sigma_pred must have the same shape.")

    sigma_std = max(float(sigma_i2_std), float(sigma_std_floor))
    residual = np.abs(sigma_pred - float(sigma_i2_measured))
    cost = (residual / sigma_std) ** 2

    if prev_log10_cn2 is not None:
        log_cn2 = np.log10(cn2_grid)
        cost = cost + ((log_cn2 - float(prev_log10_cn2)) / float(tau_log10)) ** 2

    best_idx = int(np.argmin(cost))
    return float(cn2_grid[best_idx])


if __name__ == "__main__":
    # 简易自测：sigma_std 应随 n_blocks 变化而稳定在合理量级。
    rng = np.random.default_rng(123)
    i = np.abs(rng.normal(size=20000))  # 非负近似
    s_mean, s_std = estimate_sigma_i2_uncertainty(i, n_blocks=20)
    s_direct = scintillation_index(i)
    print("Direct sigma_I^2:", s_direct)
    print("Block sigma_I^2 mean:", s_mean, "std:", s_std)


from __future__ import annotations

import numpy as np

from src.channel.turbulence import gamma_gamma_params, gamma_gamma_pdf, sigma_r2

EPS = 1e-12


def scintillation_index(intensity: np.ndarray) -> float:
    m = np.mean(intensity)
    v = np.var(intensity)
    return float(v / (m**2 + EPS))


def estimate_tof_distance_m(delay_samples: int, fs_hz: float, c: float) -> float:
    tof = delay_samples / fs_hz
    return float(c * tof)


def estimate_attenuation_coeff(preamble_rx_waveform: np.ndarray, preamble_tx_waveform: np.ndarray, distance_m: float) -> float:
    """
    Estimate atmospheric attenuation coefficient (m⁻¹) from preamble waveform via
    coherent matched-filter channel-gain estimation.

    Uses only quantities available at the receiver:
    - ``preamble_rx_waveform``: received preamble waveform segment (field amplitude)
    - ``preamble_tx_waveform``: known transmitted preamble waveform (reconstructed locally)

    Method
    ------
    The complex channel gain is estimated coherently::

        h_hat = (s†·r) / (s†·s)

    where s = preamble_tx_waveform, r = preamble_rx_waveform.
    The coherent estimate gives field-amplitude gain; it is squared to obtain
    power gain for the Beer-Lambert inversion.

    Notes
    -----
    - Inputs are expected in the **field amplitude** domain (complex baseband I/Q).
    - The coherent processing gain improves SNR proportionally to ||s||².
    - AWGN is uncorrelated with the known preamble (E[s†·n] = 0),
      so noise bias vanishes for large N.
    - Turbulence induces a small downward bias on the estimated power gain
      (E[sqrt(turb)] < sqrt(E[turb]) = 1 by Jensen's inequality), which results
      in a slight upward bias on the estimated attenuation coefficient.
      This bias is negligible in weak turbulence (σ_R² << 1) and grows with
      scintillation strength.
    - No demodulation-gain calibration needed — estimation occurs at the
      raw waveform level.

    Beer-Lambert law: P_rx / P_tx = exp(-coeff * L)
    => coeff = -ln(P_rx / P_tx) / L
    """
    if preamble_rx_waveform.size == 0 or preamble_tx_waveform.size == 0:
        return 0.0
    rx = np.asarray(preamble_rx_waveform, dtype=np.complex128).ravel()
    tx = np.asarray(preamble_tx_waveform, dtype=np.complex128).ravel()
    n = min(rx.size, tx.size)
    rx, tx = rx[:n], tx[:n]
    # Coherent channel gain (matched filter in discrete time).
    # For field-amplitude input, h_hat ≈ sqrt(atten) * E[sqrt(turb)] (amplitude gain).
    num = float(np.vdot(tx, rx).real)
    den = float(np.vdot(tx, tx).real)
    h_hat = num / max(den, EPS)
    # Convert amplitude gain → power gain for Beer-Lambert inversion.
    power_gain = abs(h_hat) ** 2
    if power_gain <= 1e-12:
        return 0.0
    # Beer-Lambert: power_gain = exp(-coeff * distance_m)
    coeff = -np.log(power_gain) / max(distance_m, 1e-12)
    return float(max(coeff, 0.0))


def theoretical_scintillation_index(alpha: float, beta: float) -> float:
    return float(1.0 / alpha + 1.0 / beta + 1.0 / (alpha * beta))


def estimate_cn2_from_scintillation(
    sigma_i2_measured: float,
    wavelength_m: float,
    distance_m: float,
    cn2_grid: np.ndarray | None = None,
) -> float:
    if cn2_grid is None:
        cn2_grid = np.logspace(-17, -12, 400)
    errs = []
    for cn2 in cn2_grid:
        alpha, beta = gamma_gamma_params(cn2=float(cn2), wavelength_m=wavelength_m, distance_m=distance_m)
        sigma_pred = theoretical_scintillation_index(alpha, beta)
        errs.append(abs(sigma_pred - sigma_i2_measured))
    best_idx = int(np.argmin(errs))
    return float(cn2_grid[best_idx])


def _js_divergence(p: np.ndarray, q: np.ndarray, eps: float = EPS) -> float:
    p_safe = p + eps
    p_safe /= p_safe.sum()
    q_safe = q + eps
    q_safe /= q_safe.sum()
    m = 0.5 * (p_safe + q_safe)
    kl_pm = float(np.sum(p_safe * np.log(p_safe / m)))
    kl_qm = float(np.sum(q_safe * np.log(q_safe / m)))
    return 0.5 * (kl_pm + kl_qm)


def _gg_pdf_safe(bin_centers: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Gamma-Gamma PDF — delegates to the log-space-safe implementation in turbulence.py."""
    return gamma_gamma_pdf(bin_centers, alpha, beta)


def estimate_cn2_from_pdf_fit(
    intensity_samples: np.ndarray,
    wavelength_m: float,
    distance_m: float,
    cn2_grid: np.ndarray | None = None,
    n_bins: int = 100,
    *,
    return_diagnostics: bool = False,
) -> tuple[float, float] | dict:
    """
    Estimate Cn2 by fitting the full Gamma-Gamma PDF via Jensen-Shannon divergence.

    Compared to estimate_cn2_from_scintillation() which only uses the second-order
    statistic (scintillation index), this method exploits the full intensity distribution
    shape and may better distinguish Cn2 values where sigma_I^2 saturates.

    Args:
        intensity_samples: Measured optical intensity samples (arbitrary scale).
        wavelength_m: Optical wavelength (m).
        distance_m: Link distance (m).
        cn2_grid: Candidate Cn2 values to search over (default logspace(-17, -12, 200)).
        n_bins: Number of histogram bins for intensity distribution.
        return_diagnostics: If True, return dict with second-best JS info.

    Returns:
        (cn2_hat, fit_score) if return_diagnostics=False (default).
        dict with keys cn2, js, second_best_cn2, second_best_js, js_ratio
        if return_diagnostics=True.
    """
    if cn2_grid is None:
        cn2_grid = np.logspace(-17, -12, 200)
    cn2_grid_arr = np.asarray(cn2_grid, dtype=float)

    # Normalize to unit mean — gamma_gamma_pdf models distribution with E[I] = 1.
    intensity_norm = intensity_samples / (np.mean(intensity_samples) + EPS)

    # Histogram of normalized intensity
    p99_99 = float(np.percentile(intensity_norm, 99.99))
    hist, bin_edges = np.histogram(
        intensity_norm, bins=n_bins, range=(0.0, max(p99_99, 1e-12)), density=True,
    )
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    p = hist / (hist.sum() + EPS)  # normalize to discrete probability mass

    best_js = float("inf")
    best_cn2 = float(cn2_grid_arr[0])
    # Track second-best for JS contrast analysis
    second_js = float("inf")
    second_cn2 = float(cn2_grid_arr[0])

    # For each candidate Cn2, compute theoretical PDF and JS divergence vs histogram.
    # Use the log-safe PDF computation for all candidates to handle the full Cn2 range
    # from weak (alpha >> 100) to strong turbulence without numerical overflow.
    bin_width = bin_edges[1] - bin_edges[0]
    for cn2_candidate in cn2_grid_arr:
        alpha_c, beta_c = gamma_gamma_params(
            cn2=float(cn2_candidate), wavelength_m=wavelength_m, distance_m=distance_m,
        )

        # Use log-safe PDF for all candidates (handles gamma overflow for large shapes)
        pdf_vals = _gg_pdf_safe(bin_centers, alpha_c, beta_c)

        # Convert density to approximate probability mass on the finite bin range
        p_mass = p  # already normalized to sum=1
        q_mass = pdf_vals * bin_width
        q_sum = q_mass.sum()
        if q_sum <= 0 or not np.isfinite(q_sum):
            continue
        q_mass /= q_sum  # normalize to sum=1 for fair JS comparison

        js_val = _js_divergence(p_mass, q_mass)

        if js_val < best_js:
            second_js = best_js
            second_cn2 = best_cn2
            best_js = js_val
            best_cn2 = float(cn2_candidate)
        elif js_val < second_js:
            second_js = js_val
            second_cn2 = float(cn2_candidate)

    # Fallback: if no valid candidate or fit quality poor (JS too high), use scintillation.
    # A well-matched PDF fit gives JS ~ 3e-4; a truncated-grid mismatch gives JS > 0.005.
    fallback_used = False
    if best_js == float("inf") or best_js > 0.005:
        sigma_i2 = float(
            np.var(intensity_norm) / (np.mean(intensity_norm) ** 2 + EPS),
        )
        best_cn2 = estimate_cn2_from_scintillation(
            sigma_i2_measured=sigma_i2,
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            cn2_grid=cn2_grid_arr,
        )
        fallback_used = True

    if return_diagnostics:
        js_ratio = second_js / best_js if (best_js > 0 and best_js < float("inf")) else float("nan")
        return {
            "cn2": best_cn2,
            "js": best_js,
            "second_best_cn2": second_cn2,
            "second_best_js": second_js,
            "js_ratio": js_ratio,
            "fallback_used": fallback_used,
        }
    return best_cn2, best_js


def select_sf_from_cn2(
    cn2: float,
    wavelength_m: float,
    distance_m: float,
    table: dict | None = None,
) -> int:
    """
    Select spreading factor based on turbulence strength (σ_R²).

    Maps σ_R² → SF using a threshold table:
        σ_R² < t1 → SF = smallest (highest data rate)
        t1 ≤ σ_R² < t2 → SF = ...
        ...
        σ_R² ≥ last_threshold → SF = largest (max robustness)

    The table keys are the upper bounds (σ_R² thresholds), values are
    the corresponding SF.  Example default:
        {0.1: 7, 0.3: 15, 1.0: 31, inf: 63}

    Args:
        cn2: Refractive index structure constant.
        wavelength_m: Optical wavelength (m).
        distance_m: Link distance (m).
        table: σ_R² threshold → SF mapping.  Keys should be in ascending order
               and the last key should be infinity (or a very large number).

    Returns:
        Selected SF (int, one of {7, 15, 31, 63} by default).
    """
    if table is None:
        table = {0.1: 7, 0.3: 15, 1.0: 31, float("inf"): 63}
    sr2 = sigma_r2(cn2=float(cn2), wavelength_m=wavelength_m, distance_m=distance_m)
    sorted_thresholds = sorted(table.keys())
    for thresh in sorted_thresholds:
        if sr2 < thresh:
            return int(table[thresh])
    return int(table[sorted_thresholds[-1]])


def estimate_cn2(
    intensity_samples: np.ndarray,
    wavelength_m: float,
    distance_m: float,
    method: str = "hybrid",
    cn2_grid: np.ndarray | None = None,
    n_bins: int = 100,
    *,
    return_diagnostics: bool = False,
) -> float | dict:
    """
    Unified Cn2 estimation entry point.

    Three methods:
      - ``"scintillation"`` — second-order scintillation index grid search.
      - ``"pdf_fit"`` — full Gamma-Gamma PDF fit via Jensen-Shannon divergence.
      - ``"hybrid"`` (default) — σ_I²-gated switching at threshold 0.05:
        weak turbulence → scintillation (low variance);
        σ_I² ≥ 0.05 → PDF fit (avoids saturation error).

    Args:
        intensity_samples: Measured optical intensity samples (arbitrary scale).
        wavelength_m: Optical wavelength (m).
        distance_m: Link distance (m).
        method: ``"scintillation"``, ``"pdf_fit"``, or ``"hybrid"`` (default).
        cn2_grid: Candidate Cn2 grid (default logspace(-17, -12, 200)).
        n_bins: Histogram bins for the PDF fit (only used with ``"pdf_fit"``
                or ``"hybrid"``).
        return_diagnostics: If True, return detailed diagnostics dict.

    Returns:
        float: Estimated Cn2 (if ``return_diagnostics=False``).
        dict: Diagnostic info (if ``return_diagnostics=True``).
    """
    if method == "scintillation":
        sigma_i2 = scintillation_index(intensity_samples)
        cn2_hat = estimate_cn2_from_scintillation(
            sigma_i2_measured=sigma_i2,
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            cn2_grid=cn2_grid,
        )
        if return_diagnostics:
            return {"cn2": float(cn2_hat), "method": "scintillation", "sigma_i2": float(sigma_i2)}
        return float(cn2_hat)

    if method == "pdf_fit":
        result = estimate_cn2_from_pdf_fit(
            intensity_samples,
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            cn2_grid=cn2_grid,
            n_bins=n_bins,
            return_diagnostics=return_diagnostics,
        )
        if return_diagnostics:
            result["method"] = "pdf_fit"
            return result
        cn2_hat = float(result[0])
        return cn2_hat

    if method == "hybrid":
        return estimate_cn2_hybrid(
            intensity_samples,
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            gate_strategy="scint_index",
            gate_threshold=0.05,
            cn2_grid=cn2_grid,
            n_bins=n_bins,
            return_diagnostics=return_diagnostics,
        )

    valid = ["scintillation", "pdf_fit", "hybrid"]
    raise ValueError(f"Unknown method={method!r}. Choose from {valid}")


def estimate_cn2_hybrid(
    intensity_samples: np.ndarray,
    wavelength_m: float,
    distance_m: float,
    gate_strategy: str = "scint_index",
    gate_threshold: float = 0.5,
    cn2_grid: np.ndarray | None = None,
    n_bins: int = 100,
    *,
    return_diagnostics: bool = False,
) -> float | dict:
    """
    Hybrid Cn2 estimation: uses simple scintillation index in weak turbulence
    and the full Gamma-Gamma PDF fit in strong/saturated turbulence.

    Three gate strategies control the switching:

      - ``"scint_index"`` (default)
          σ_I² < threshold → scintillation, else → PDF fit.
          Rationale: σ_I² is a direct proxy for turbulence strength; cheap gate.
      - ``"js"``
          PDF-fit JS_best < threshold → scintillation, else → PDF fit.
          Rationale: when the PDF fit finds a perfect match (low JS) the simple
          estimator already performs well and with lower variance.
      - ``"js_ratio"``
          JS_2nd / JS_best < threshold → scintillation, else → PDF fit.
          Rationale: low JS contrast means no candidate stands out (weak
          regime); high contrast means a clear best fit (strong regime).

    Args:
        intensity_samples: Measured optical intensity samples (arbitrary scale).
        wavelength_m: Optical wavelength (m).
        distance_m: Link distance (m).
        gate_strategy: One of ``"scint_index"``, ``"js"``, ``"js_ratio"``.
        gate_threshold: Threshold value for the chosen gate.
        cn2_grid: Candidate Cn2 grid (default logspace(-17, -12, 200)).
        n_bins: Histogram bins for the PDF fit.
        return_diagnostics: If True, return detailed diagnostics dict.

    Returns:
        float: Estimated Cn2 (if ``return_diagnostics=False``).
        dict: Diagnostic dict with keys ``cn2``, ``method_used``, ``gate_value``,
              ``scint_cn2``, ``pdf_cn2``, etc. (if ``return_diagnostics=True``).
    """
    if cn2_grid is None:
        cn2_grid_arr = np.logspace(-17, -12, 200)
    else:
        cn2_grid_arr = np.asarray(cn2_grid, dtype=float)

    # Always compute the cheap scintillation-based estimate
    sigma_i2 = scintillation_index(intensity_samples)
    cn2_scint = estimate_cn2_from_scintillation(
        sigma_i2_measured=sigma_i2,
        wavelength_m=wavelength_m,
        distance_m=distance_m,
        cn2_grid=cn2_grid_arr,
    )

    method: str = "scintillation"
    cn2_hat: float = cn2_scint
    gate_val: float = 0.0
    pdf_result: dict | None = None

    if gate_strategy == "scint_index":
        gate_val = sigma_i2
        if sigma_i2 >= gate_threshold:
            pdf_result = estimate_cn2_from_pdf_fit(
                intensity_samples,
                wavelength_m=wavelength_m,
                distance_m=distance_m,
                cn2_grid=cn2_grid_arr,
                n_bins=n_bins,
                return_diagnostics=True,
            )
            cn2_hat = pdf_result["cn2"]
            method = "pdf_fit"
    else:
        # JS / JS-ratio strategies: need PDF diagnostics first to evaluate gate
        pdf_result = estimate_cn2_from_pdf_fit(
            intensity_samples,
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            cn2_grid=cn2_grid_arr,
            n_bins=n_bins,
            return_diagnostics=True,
        )

        if gate_strategy == "js":
            gate_val = pdf_result["js"]
        elif gate_strategy == "js_ratio":
            gate_val = pdf_result["js_ratio"]
        else:
            raise ValueError(f"Unknown gate_strategy: {gate_strategy!r}")

        if np.isnan(gate_val) or not (gate_val < gate_threshold):
            # Gate says "strong turbulence" — use the PDF-fit result
            cn2_hat = pdf_result["cn2"]
            method = "pdf_fit"
        # else: keep the pre-computed scintillation result

    if return_diagnostics:
        return {
            "cn2": float(cn2_hat),
            "method_used": method,
            "gate_value": float(gate_val),
            "gate_strategy": gate_strategy,
            "gate_threshold": float(gate_threshold),
            "scint_cn2": float(cn2_scint),
            "sigma_i2": float(sigma_i2),
            "pdf_cn2": float(pdf_result["cn2"]) if pdf_result is not None else float("nan"),
            "pdf_js": float(pdf_result["js"]) if pdf_result is not None else float("nan"),
            "pdf_js_ratio": float(pdf_result["js_ratio"]) if pdf_result is not None else float("nan"),
            "pdf_fallback": bool(pdf_result.get("fallback_used", False)) if pdf_result is not None else False,
        }

    return float(cn2_hat)


class Cn2Smoother:
    """EMA-based temporal smoother for Cn2 estimates.

    Operates in log10 domain because Cn2 spans orders of magnitude (10⁻¹⁷–10⁻¹²).
    Log-domain smoothing preserves relative accuracy: a 2× fluctuation at 10⁻¹⁴
    and at 10⁻¹⁶ produce the same log-distance contribution.

    The smoothing factor *alpha* (0 < α ≤ 1) controls the trade-off:
      - α → 1:  fast response, little noise reduction (raw values pass through)
      - α → 0:  heavy smoothing, slow to track real changes

    Typical FSO turbulence coherence time is 5–10 ms; with frame rates of
    10–100 Hz, α ≈ 0.3–0.5 provides a reasonable balance.
    """

    def __init__(self, alpha: float = 0.3) -> None:
        if not 0 < alpha <= 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha: float = alpha
        self._smoothed_log: float | None = None

    def update(self, raw_cn2: float) -> float:
        """Ingest a raw Cn2 estimate and return the smoothed value.

        The first call initialises the filter; subsequent calls apply
        EMA in log10 space.
        """
        log_raw = np.log10(max(float(raw_cn2), 1e-30))
        if self._smoothed_log is None:
            self._smoothed_log = log_raw
        else:
            self._smoothed_log = (
                self.alpha * log_raw + (1.0 - self.alpha) * self._smoothed_log
            )
        return float(10.0 ** self._smoothed_log)

    @property
    def smoothed(self) -> float | None:
        """Current smoothed value, or None if no data has been ingested."""
        if self._smoothed_log is None:
            return None
        return float(10.0 ** self._smoothed_log)

    def reset(self) -> None:
        """Clear internal state.  Next update() will reinitialise."""
        self._smoothed_log = None


def estimate_tof_jitter_from_correlation(peaks: np.ndarray) -> float:
    """Estimate ToF jitter sigma_tau^2 from multi-frame correlation peak positions.

    Args:
        peaks: Array of correlation peak indices across consecutive frames.

    Returns:
        Variance of peak positions (samples^2).  0.0 if fewer than 2 frames.
    """
    peaks = np.asarray(peaks, dtype=float).ravel()
    if peaks.size < 2:
        return 0.0
    return float(np.var(peaks, ddof=1))


def estimate_cn2_dual_moment(
    sigma_i2: float,
    sigma_tau2_samples: float,
    distance_m: float,
    wavelength_m: float,
    sampling_rate_hz: float,
    *,
    rx_aperture_diameter_m: float = 0.05,
    wave_type: str = "spherical",
    cn2_grid: np.ndarray | None = None,
    cn2_si: float | None = None,
) -> float:
    """Dual-moment Cn2 estimation combining scintillation index and ToF jitter.

    In weak turbulence the scintillation index (sigma_I^2) is reliable.
    In strong/saturated turbulence (sigma_I^2 > ~0.5) the ToF-based estimate
    provides complementary information because phase effects (arrival-angle
    fluctuations -> ToF jitter) do not saturate.

    Fusion uses a linear weight schedule on sigma_I^2:
        sigma_I^2 < 0.5  →  w_si = 1.0   (fully trust SI)
        0.5–2.0          →  w_si = 1.0 - (sigma_I^2 - 0.5) / 1.5  (linear blend)
        sigma_I^2 > 2.0  →  w_si = 0.0   (fully trust ToF)

    Args:
        sigma_i2: Measured scintillation index.
        sigma_tau2_samples: ToF jitter variance (samples^2), from
            ``estimate_tof_jitter_from_correlation``.  Pass 0.0 for single-frame
            fallback (returns pure SI-based estimate).
        distance_m: Link distance (m).
        wavelength_m: Optical wavelength (m).
        sampling_rate_hz: Sampling rate of the chip-level correlation (Hz).
        rx_aperture_diameter_m: Receiver aperture diameter (m).
        wave_type: ``"spherical"`` (default) or ``"plane"``.
        cn2_grid: Optional custom Cn2 grid for the SI-based grid search.
        cn2_si: Optional pre-computed SI-based Cn2.  If None, computed
            internally from ``sigma_i2``.

    Returns:
        Combined Cn2 estimate (float).  Falls back to pure SI-based estimate
        when ToF data is insufficient (sigma_tau2_samples <= 0).
    """
    # --- SI-based estimate ---
    if cn2_si is None:
        cn2_si = estimate_cn2_from_scintillation(
            sigma_i2_measured=float(sigma_i2),
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            cn2_grid=cn2_grid,
        )

    # --- Fallback: no ToF data ---
    if sigma_tau2_samples <= 0:
        return float(cn2_si)

    # --- ToF-based estimate ---
    sigma_tau_s = np.sqrt(float(sigma_tau2_samples)) / max(float(sampling_rate_hz), 1.0)
    # Arrival-angle variance from ToF jitter (simplified geometric model)
    sigma_alpha2 = (sigma_tau_s * 3e8 / max(float(rx_aperture_diameter_m), 1e-12)) ** 2
    # Coefficient depends on wave type
    coeff_tof = 1.1 if wave_type == "spherical" else 2.91
    cn2_tof = sigma_alpha2 / (coeff_tof * max(float(distance_m), 1.0))

    if cn2_tof <= 0 or not np.isfinite(cn2_tof):
        return float(cn2_si)

    # --- Fusion weight ---
    si2 = float(sigma_i2)
    if si2 < 0.5:
        w_si = 1.0
    elif si2 > 2.0:
        w_si = 0.0
    else:
        w_si = 1.0 - (si2 - 0.5) / 1.5

    return float(w_si * cn2_si + (1.0 - w_si) * cn2_tof)


def bootstrap_uncertainty(
    intensity_samples: np.ndarray,
    n_bootstrap: int = 200,
    rng: np.random.Generator | None = None,
) -> float:
    """
    Estimate SI uncertainty via bootstrap resampling.

    Resamples intensity_samples with replacement n_bootstrap times,
    computes scintillation_index for each resample, and returns the
    coefficient of variation (std/mean) of the bootstrap distribution.
    Normalized to [0, 1] via 1 - exp(-cv * scale_factor).

    Args:
        intensity_samples: Optical intensity samples (arbitrary scale).
        n_bootstrap: Number of bootstrap resamples.
        rng: Optional random generator for reproducibility.

    Returns:
        Uncertainty in [0, 1], where 0 = low uncertainty, 1 = high uncertainty.
    """
    if rng is None:
        rng = np.random.default_rng()
    n = len(intensity_samples)
    si_vals = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        si_vals[i] = scintillation_index(intensity_samples[idx])
    cv = np.std(si_vals) / max(np.mean(si_vals), EPS)
    # Map CV to [0, 1] via exponential saturation
    uncertainty = 1.0 - float(np.exp(-cv * 2.0))
    return min(max(uncertainty, 0.0), 1.0)


def estimate_cn2_dual_moment_v2(
    sigma_i2: float,
    sigma_tau2_samples: float,
    distance_m: float,
    wavelength_m: float,
    sampling_rate_hz: float,
    intensity_samples: np.ndarray | None = None,
    precomputed_unc: float | None = None,
    *,
    rx_aperture_diameter_m: float = 0.05,
    wave_type: str = "spherical",
    cn2_grid: np.ndarray | None = None,
    cn2_si: float | None = None,
    return_weights: bool = False,
) -> float | tuple[float, float, float]:
    """
    Dual-moment Cn2 estimation with bootstrap uncertainty-based gating.

    Same SI and ToF estimation logic as :func:`estimate_cn2_dual_moment`,
    but replaces the sigma_I^2-based weight schedule with a bootstrap
    uncertainty-based schedule.

    Weight schedule (uncertainty in [0, 1]):
        uncertainty < 0.1  -> w_si = 1.0
        uncertainty > 0.9  -> w_si = 0.0
        else               -> w_si = 1.0 - (uncertainty - 0.1) / 0.8

    Args:
        sigma_i2: Measured scintillation index.
        sigma_tau2_samples: ToF jitter variance (samples^2).
        distance_m: Link distance (m).
        wavelength_m: Optical wavelength (m).
        sampling_rate_hz: Sampling rate of the chip-level correlation (Hz).
        intensity_samples: Used to compute bootstrap uncertainty if
            ``precomputed_unc`` not provided.
        precomputed_unc: Pre-computed uncertainty in [0, 1].
        rx_aperture_diameter_m: Receiver aperture diameter (m).
        wave_type: ``"spherical"`` (default) or ``"plane"``.
        cn2_grid: Optional custom Cn2 grid for the SI-based grid search.
        cn2_si: Optional pre-computed SI-based Cn2.
        return_weights: If True, return ``(cn2_dual, w_si, uncertainty)``.

    Returns:
        Combined Cn2 estimate (float), or ``(cn2_dual, w_si, uncertainty)``
        tuple if ``return_weights=True``.
    """
    # --- SI-based estimate ---
    if cn2_si is None:
        cn2_si = estimate_cn2_from_scintillation(
            sigma_i2_measured=float(sigma_i2),
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            cn2_grid=cn2_grid,
        )

    # --- Fallback: no ToF data ---
    if sigma_tau2_samples <= 0:
        if return_weights:
            return float(cn2_si), 1.0, 0.0
        return float(cn2_si)

    # --- ToF-based estimate ---
    sigma_tau_s = np.sqrt(float(sigma_tau2_samples)) / max(float(sampling_rate_hz), 1.0)
    sigma_alpha2 = (sigma_tau_s * 3e8 / max(float(rx_aperture_diameter_m), 1e-12)) ** 2
    coeff_tof = 1.1 if wave_type == "spherical" else 2.91
    cn2_tof = sigma_alpha2 / (coeff_tof * max(float(distance_m), 1.0))

    if cn2_tof <= 0 or not np.isfinite(cn2_tof):
        if return_weights:
            return float(cn2_si), 1.0, 0.0
        return float(cn2_si)

    # --- Bootstrap uncertainty ---
    uncertainty: float
    if precomputed_unc is not None:
        uncertainty = float(precomputed_unc)
    elif intensity_samples is not None:
        uncertainty = bootstrap_uncertainty(intensity_samples)
    else:
        uncertainty = 0.0

    # --- Fusion weight ---
    if uncertainty < 0.1:
        w_si = 1.0
    elif uncertainty > 0.9:
        w_si = 0.0
    else:
        w_si = 1.0 - (uncertainty - 0.1) / 0.8

    cn2_dual = float(w_si * cn2_si + (1.0 - w_si) * cn2_tof)

    if return_weights:
        return cn2_dual, float(w_si), uncertainty
    return cn2_dual


def subframe_si_consistency(
    intensity_samples: np.ndarray,
    wavelength_m: float,
    distance_m: float,
    n_subframes: int = 20,
    cn2_grid: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray]:
    """
    Evaluate Cn2 estimation consistency across subframes.

    Permutes the intensity samples, splits them into n_subframes, computes
    an SI-based Cn2 estimate per subframe, and returns the log10-scale
    interquartile-range dispersion as a measure of cross-frame consistency.

    Low dispersion means the SI estimate is stable across subframes (strong
    consistency, high confidence in SI).  High dispersion indicates large
    subframe-to-subframe variation (low confidence in SI), suggesting the
    ToF-based estimate should receive more weight in dual-moment fusion.

    Args:
        intensity_samples: Optical intensity samples (arbitrary scale).
        wavelength_m: Optical wavelength (m).
        distance_m: Link distance (m).
        n_subframes: Number of subframes to split into.
        cn2_grid: Candidate Cn2 grid for the SI grid search
            (default logspace(-17, -12, 400)).
        rng: Optional random generator for reproducibility.

    Returns:
        (dispersion, valid_estimates):
            dispersion: IQR(log10(Cn2)) / max(|median(log10(Cn2))|, EPS),
                normalised log10-scale spread.  Returns 0.0 if the check
                cannot be performed (too few samples, too few valid estimates).
            valid_estimates: 1-D array of valid Cn2 estimates from each
                subframe (may be empty).
    """
    if rng is None:
        rng = np.random.default_rng()

    n_total = int(len(intensity_samples))
    subframe_size = n_total // n_subframes

    # Minimum subframe size of at least 100 samples
    if subframe_size < 100:
        return (0.0, np.array([], dtype=float))

    if cn2_grid is None:
        cn2_grid = np.logspace(-17, -12, 400)

    # Permute and split
    perm = rng.permutation(intensity_samples)
    # Trim to exact multiple of n_subframes
    trimmed = perm[:subframe_size * n_subframes]
    subframes = trimmed.reshape(n_subframes, subframe_size)

    estimates = []
    for i in range(n_subframes):
        si = scintillation_index(subframes[i])
        cn2_est = estimate_cn2_from_scintillation(
            sigma_i2_measured=si,
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            cn2_grid=cn2_grid,
        )
        estimates.append(cn2_est)

    estimates_arr = np.array(estimates, dtype=float)
    # Filter valid estimates — finite, positive
    valid_mask = np.isfinite(estimates_arr) & (estimates_arr > 0)
    valid = estimates_arr[valid_mask]

    # At least 4 valid subframes required
    if valid.size < 4:
        return (0.0, valid)

    # Compute dispersion in log10 space
    log_estimates = np.log10(valid)
    median_val = np.median(log_estimates)
    q1, q3 = np.percentile(log_estimates, [25, 75])
    dispersion = float((q3 - q1) / max(abs(median_val), EPS))

    return (dispersion, valid)


def estimate_cn2_dual_moment_v3(
    sigma_i2: float,
    sigma_tau2_samples: float,
    distance_m: float,
    wavelength_m: float,
    sampling_rate_hz: float,
    intensity_samples: np.ndarray | None = None,
    dispersion: float | None = None,
    *,
    rx_aperture_diameter_m: float = 0.05,
    wave_type: str = "spherical",
    cn2_grid: np.ndarray | None = None,
    cn2_si: float | None = None,
    n_subframes: int = 20,
    return_diagnostics: bool = False,
) -> float | dict:
    """
    Dual-moment Cn2 estimation with cross-frame SI consistency gating.

    Replaces the sigma_I^2 amplitude gating (v1) and the bootstrap uncertainty
    gating (v2) with a gating strategy based on the cross-subframe consistency
    of SI-based Cn2 estimates.

    Rationale: when the SI-based Cn2 estimate is stable across subframes
    (low dispersion in log10 space), the SI estimate is trustworthy and
    receives high weight.  When subframe estimates disagree strongly
    (high dispersion), the SI estimate is unreliable and the ToF-based
    estimate dominates.

    Weight schedule (dispersion in log10 IQR / |median|):
        dispersion < 0.05  -> w_si = 1.0   (fully trust SI)
        dispersion > 0.5   -> w_si = 0.0   (fully trust ToF)
        else               -> w_si = 1.0 - (dispersion - 0.05) / 0.45

    Args:
        sigma_i2: Measured scintillation index.
        sigma_tau2_samples: ToF jitter variance (samples^2).
        distance_m: Link distance (m).
        wavelength_m: Optical wavelength (m).
        sampling_rate_hz: Sampling rate (Hz).
        intensity_samples: Full intensity sample array.  Used to compute
            subframe consistency when ``dispersion`` is not provided.
        dispersion: Pre-computed subframe consistency dispersion.
            If neither ``dispersion`` nor ``intensity_samples`` is given,
            dispersion defaults to 0.0 (fully trust SI).
        rx_aperture_diameter_m: Receiver aperture diameter (m).
        wave_type: ``"spherical"`` (default) or ``"plane"``.
        cn2_grid: Optional custom Cn2 grid for the SI-based grid search.
        cn2_si: Optional pre-computed SI-based Cn2.
        n_subframes: Number of subframes for consistency check.
        return_diagnostics: If True, return dict with full diagnostic info.

    Returns:
        Combined Cn2 estimate (float), or dict with keys ``cn2``, ``w_si``,
        ``dispersion``, ``cn2_si``, ``cn2_tof``, ``cn2_subframes`` when
        ``return_diagnostics=True``.
    """
    # --- SI-based estimate ---
    if cn2_si is None:
        cn2_si = estimate_cn2_from_scintillation(
            sigma_i2_measured=float(sigma_i2),
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            cn2_grid=cn2_grid,
        )

    # --- Fallback: no ToF data ---
    if sigma_tau2_samples <= 0:
        if return_diagnostics:
            return {
                "cn2": float(cn2_si),
                "w_si": 1.0,
                "dispersion": 0.0,
                "cn2_si": float(cn2_si),
                "cn2_tof": float("nan"),
                "cn2_subframes": np.array([], dtype=float),
            }
        return float(cn2_si)

    # --- ToF-based estimate ---
    sigma_tau_s = np.sqrt(float(sigma_tau2_samples)) / max(float(sampling_rate_hz), 1.0)
    sigma_alpha2 = (sigma_tau_s * 3e8 / max(float(rx_aperture_diameter_m), 1e-12)) ** 2
    coeff_tof = 1.1 if wave_type == "spherical" else 2.91
    cn2_tof = sigma_alpha2 / (coeff_tof * max(float(distance_m), 1.0))

    if cn2_tof <= 0 or not np.isfinite(cn2_tof):
        if return_diagnostics:
            return {
                "cn2": float(cn2_si),
                "w_si": 1.0,
                "dispersion": 0.0,
                "cn2_si": float(cn2_si),
                "cn2_tof": float("nan"),
                "cn2_subframes": np.array([], dtype=float),
            }
        return float(cn2_si)

    # --- Dispersion computation ---
    cn2_subframes_arr: np.ndarray = np.array([], dtype=float)
    if dispersion is not None:
        dispersion_val = float(dispersion)
    elif intensity_samples is not None:
        dispersion_val, cn2_subframes_arr = subframe_si_consistency(
            intensity_samples=intensity_samples,
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            n_subframes=n_subframes,
            cn2_grid=cn2_grid,
        )
    else:
        dispersion_val = 0.0

    # --- Fusion weight ---
    if dispersion_val < 0.05:
        w_si = 1.0
    elif dispersion_val > 0.5:
        w_si = 0.0
    else:
        w_si = 1.0 - (dispersion_val - 0.05) / 0.45

    cn2_dual = float(w_si * cn2_si + (1.0 - w_si) * cn2_tof)

    if return_diagnostics:
        return {
            "cn2": cn2_dual,
            "w_si": float(w_si),
            "dispersion": float(dispersion_val),
            "cn2_si": float(cn2_si),
            "cn2_tof": float(cn2_tof),
            "cn2_subframes": cn2_subframes_arr,
        }

    return cn2_dual


def estimate_cn2_dual_moment_v4(
    sigma_i2: float,
    sigma_tau2_samples: float,
    distance_m: float,
    wavelength_m: float,
    sampling_rate_hz: float,
    *,
    rx_aperture_diameter_m: float = 0.05,
    wave_type: str = "spherical",
    cn2_grid: np.ndarray | None = None,
    cn2_si: float | None = None,
    tau_lo2: float = 5e-13,
    tau_hi2: float = 5e-12,
    return_diagnostics: bool = False,
) -> float | dict:
    """
    Dual-moment Cn2 estimation with ToF-credibility gating (v4).

    Inverts the gating philosophy of v1-v3: instead of asking "is SI failing?"
    (unanswerable in saturation), asks "is ToF measurable?" (always answerable
    because sigma_tau2 is monotonic in Cn2 across the full range).

    Weight schedule (ToF variance in samples^2):
        sigma_tau2 < tau_lo2   -> w_tof = 0.0  (ToF below noise floor, pure SI)
        tau_lo2 <= sigma_tau2 <= tau_hi2 -> linear blend
        sigma_tau2 > tau_hi2   -> w_tof = 1.0  (ToF reliable, SI saturated)

    Args:
        sigma_i2: Measured scintillation index.
        sigma_tau2_samples: ToF jitter variance (samples^2).
        distance_m: Link distance (m).
        wavelength_m: Optical wavelength (m).
        sampling_rate_hz: Sampling rate (Hz).
        rx_aperture_diameter_m: Receiver aperture diameter (m).
        wave_type: "spherical" (default) or "plane".
        cn2_grid: Optional custom Cn2 grid for SI grid search.
        cn2_si: Optional pre-computed SI-based Cn2.
        tau_lo2: Lower ToF variance threshold (samples^2). Below this -> pure SI.
        tau_hi2: Upper ToF variance threshold (samples^2). Above this -> pure ToF.
        return_diagnostics: If True, return dict with full diagnostic info.

    Returns:
        Combined Cn2 estimate (float), or dict with keys ``cn2``, ``w_tof``,
        ``w_si``, ``cn2_si``, ``cn2_tof``, ``sigma_tau2`` when
        ``return_diagnostics=True``.
    """
    # --- SI-based estimate ---
    if cn2_si is None:
        cn2_si = estimate_cn2_from_scintillation(
            sigma_i2_measured=float(sigma_i2),
            wavelength_m=wavelength_m,
            distance_m=distance_m,
            cn2_grid=cn2_grid,
        )

    # --- Fallback: no ToF data ---
    if sigma_tau2_samples <= 0:
        if return_diagnostics:
            return {
                "cn2": float(cn2_si),
                "w_tof": 0.0,
                "w_si": 1.0,
                "cn2_si": float(cn2_si),
                "cn2_tof": float("nan"),
                "sigma_tau2": 0.0,
            }
        return float(cn2_si)

    # --- ToF-based estimate ---
    sigma_tau_s = np.sqrt(float(sigma_tau2_samples)) / max(float(sampling_rate_hz), 1.0)
    sigma_alpha2 = (sigma_tau_s * 3e8 / max(float(rx_aperture_diameter_m), 1e-12)) ** 2
    coeff_tof = 1.1 if wave_type == "spherical" else 2.91
    cn2_tof = sigma_alpha2 / (coeff_tof * max(float(distance_m), 1.0))

    if cn2_tof <= 0 or not np.isfinite(cn2_tof):
        if return_diagnostics:
            return {
                "cn2": float(cn2_si),
                "w_tof": 0.0,
                "w_si": 1.0,
                "cn2_si": float(cn2_si),
                "cn2_tof": float("nan"),
                "sigma_tau2": float(sigma_tau2_samples),
            }
        return float(cn2_si)

    # --- Fusion weight based on ToF credibility ---
    st2 = float(sigma_tau2_samples)
    tau_lo = float(tau_lo2)
    tau_hi = float(tau_hi2)

    if st2 < tau_lo:
        w_tof = 0.0
    elif st2 > tau_hi:
        w_tof = 1.0
    else:
        w_tof = (st2 - tau_lo) / (tau_hi - tau_lo)

    w_si = 1.0 - w_tof
    cn2_dual = float(w_si * cn2_si + w_tof * cn2_tof)

    if return_diagnostics:
        return {
            "cn2": cn2_dual,
            "w_tof": float(w_tof),
            "w_si": float(w_si),
            "cn2_si": float(cn2_si),
            "cn2_tof": float(cn2_tof),
            "sigma_tau2": float(st2),
        }

    return cn2_dual


if __name__ == "__main__":
    rng = np.random.default_rng(17)
    i = np.abs(1 + 0.3 * rng.normal(size=1000))
    print("Scintillation index:", scintillation_index(i))
    print("Distance (sample delay 80):", estimate_tof_distance_m(80, fs_hz=1e9, c=3e8))

    # Quick PDF fit self-test
    from src.channel.turbulence import sample_gamma_gamma

    a, b = gamma_gamma_params(cn2=1e-14, wavelength_m=1550e-9, distance_m=1000.0)
    samples = sample_gamma_gamma(size=20000, alpha=a, beta=b, rng=rng)
    cn2_hat, js = estimate_cn2_from_pdf_fit(
        samples, wavelength_m=1550e-9, distance_m=1000.0,
    )
    print(f"PDF fit self-test: true Cn2=1e-14, hat={cn2_hat:.3e}, JS={js:.4e}")

    # Quick hybrid self-test
    cn2_hyb = estimate_cn2_hybrid(
        samples, wavelength_m=1550e-9, distance_m=1000.0,
        gate_strategy="scint_index", gate_threshold=0.5,
    )
    diag = estimate_cn2_hybrid(
        samples, wavelength_m=1550e-9, distance_m=1000.0,
        gate_strategy="scint_index", gate_threshold=0.5,
        return_diagnostics=True,
    )
    print(f"Hybrid self-test: cn2={cn2_hyb:.3e}, method={diag['method_used']}, gate_val={diag['gate_value']:.4f}")

    # Cn2Smoother self-test
    smoother = Cn2Smoother(alpha=0.3)
    # Inject identical raw values — smoothed should converge toward raw
    for _ in range(10):
        smoother.update(3e-15)
    s = smoother.smoothed
    rel_err = abs(s - 3e-15) / 3e-15
    print(f"Cn2Smoother self-test: raw=3e-15, smoothed={s:.3e}, final rel_err={rel_err:.4f}")
    assert rel_err < 0.02, f"Smoother failed to converge: {rel_err:.4f}"

    # Step response: raw jumps to 1e-13, smoothed should move toward it
    for _ in range(20):
        smoother.update(1e-13)
    s2 = smoother.smoothed
    print(f"  Step response: raw=1e-13, smoothed={s2:.3e} (after 20 updates)")
    assert s2 > 1e-14, f"Step response too slow: {s2:.3e}"

    # Reset
    smoother.reset()
    assert smoother.smoothed is None
    print("  Reset [OK]")

    # estimate_tof_jitter_from_correlation self-test
    peaks_known = np.array([10, 10, 10, 10, 10], dtype=float)
    jit = estimate_tof_jitter_from_correlation(peaks_known)
    print(f"ToF jitter (const peaks): {jit:.4f} (expected 0.0)")
    assert jit == 0.0, f"Expected 0 for constant peaks, got {jit}"

    peaks_noisy = np.array([10, 12, 9, 11, 10], dtype=float)
    jit2 = estimate_tof_jitter_from_correlation(peaks_noisy)
    print(f"ToF jitter (noisy peaks): {jit2:.4f} (expected ~1.3)")
    assert jit2 > 0, f"Expected > 0 for noisy peaks, got {jit2}"

    jit3 = estimate_tof_jitter_from_correlation(np.array([5]))
    print(f"ToF jitter (single peak): {jit3:.4f} (expected 0.0)")
    assert jit3 == 0.0, f"Expected 0 for single peak, got {jit3}"
    print("  [OK]")

    # estimate_cn2_dual_moment self-test
    cn2_si = estimate_cn2_from_scintillation(0.1, wavelength_m=1550e-9, distance_m=1000.0)
    cn2_dual = estimate_cn2_dual_moment(
        sigma_i2=0.1, sigma_tau2_samples=0.0, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
    )
    print(f"Dual-moment (no ToF): cn2_si={cn2_si:.3e}, cn2_dual={cn2_dual:.3e}")
    assert abs(cn2_dual - cn2_si) / max(cn2_si, 1e-30) < 1e-6, "Should match SI-only when no ToF"

    cn2_dual_w = estimate_cn2_dual_moment(
        sigma_i2=1.5, sigma_tau2_samples=0.5, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
        cn2_si=cn2_si,
    )
    w = 1.0 - (1.5 - 0.5) / 1.5
    assert cn2_dual_w != cn2_si, "Should differ from SI-only when ToF active"
    print(f"Dual-moment (sigma_i2=1.5, sigma_tau2=0.5): {cn2_dual_w:.3e}, w_si={w:.3f}")
    print("  [OK]")

    # --- bootstrap_uncertainty self-test ---
    n_boot = 50
    boot_unc = bootstrap_uncertainty(samples, n_bootstrap=n_boot, rng=rng)
    print(f"Bootstrap uncertainty self-test (n={n_boot}): unc={boot_unc:.4f} (expected 0-1 range)")
    assert 0.0 <= boot_unc <= 1.0, f"Bootstrap uncertainty out of [0,1]: {boot_unc}"

    # Constant intensity => zero uncertainty
    const_int = np.ones(5000)
    boot_const = bootstrap_uncertainty(const_int, n_bootstrap=n_boot, rng=rng)
    print(f"  Constant intensity: unc={boot_const:.4f} (expected ~0)")
    assert boot_const < 0.1, f"Constant intensity should give low uncertainty: {boot_const}"

    # --- estimate_cn2_dual_moment_v2 self-test ---
    # Compare with original at low turbulence
    v2_result = estimate_cn2_dual_moment_v2(
        sigma_i2=0.1, sigma_tau2_samples=0.0, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
    )
    assert abs(v2_result - cn2_si) / max(cn2_si, 1e-30) < 1e-6, "v2 should match SI-only when no ToF"
    print(f"Dual-moment v2 (no ToF): {v2_result:.3e} (matches SI-only: {cn2_si:.3e}) [OK]")

    # Test with return_weights and pre-computed bootstrap_uncertainty
    v2_w, w_si_v2, unc_v2 = estimate_cn2_dual_moment_v2(
        sigma_i2=0.6, sigma_tau2_samples=0.5, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
        precomputed_unc=0.0, cn2_si=cn2_si,
        return_weights=True,
    )
    assert abs(w_si_v2 - 1.0) < 1e-6, f"unc=0 should give w_si=1, got {w_si_v2}"
    print(f"  v2 with unc=0: w_si={w_si_v2:.4f} (expected 1.0) [OK]")

    v2_w2, w_si_v22, unc_v22 = estimate_cn2_dual_moment_v2(
        sigma_i2=0.6, sigma_tau2_samples=0.5, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
        precomputed_unc=1.0, cn2_si=cn2_si,
        return_weights=True,
    )
    assert abs(w_si_v22) < 1e-6, f"unc=1 should give w_si=0, got {w_si_v22}"
    print(f"  v2 with unc=1: w_si={w_si_v22:.4f} (expected 0.0) [OK]")

    # v2 with intensity_samples (auto bootstrap)
    v2_auto, w_auto, unc_auto = estimate_cn2_dual_moment_v2(
        sigma_i2=scintillation_index(samples), sigma_tau2_samples=1.0,
        distance_m=1000.0, wavelength_m=1550e-9, sampling_rate_hz=1e9,
        intensity_samples=samples, cn2_si=cn2_si,
        return_weights=True,
    )
    print(f"  v2 auto-bootstrap: cn2={v2_auto:.3e}, w_si={w_auto:.4f}, unc={unc_auto:.4f} [OK]")
    print("All dual-moment v2 self-tests passed.")

    # --- subframe_si_consistency self-test ---
    # Weak turbulence: low dispersion expected
    disp_weak, valid_weak = subframe_si_consistency(
        samples, wavelength_m=1550e-9, distance_m=1000.0,
        n_subframes=10, rng=rng,
    )
    print(f"subframe_si_consistency (weak, Cn2=1e-14): dispersion={disp_weak:.4f}, "
          f"valid={valid_weak.size}/{10}")
    assert 0.0 <= disp_weak < 1.0, f"Dispersion out of expected range: {disp_weak}"

    # Constant intensity: dispersion should be ~0
    const_int = np.ones(5000)
    disp_const, valid_const = subframe_si_consistency(
        const_int, wavelength_m=1550e-9, distance_m=1000.0,
        n_subframes=10, rng=rng,
    )
    print(f"subframe_si_consistency (constant I): dispersion={disp_const:.4f}, "
          f"valid={valid_const.size}/{10}")
    # For truly constant intensity, the subframe SI should be ~0 everywhere,
    # and the grid search will return the smallest grid point (1e-17).
    # All subframes return the same estimate -> dispersion = 0.
    assert disp_const == 0.0, f"Constant intensity should give zero dispersion: {disp_const}"

    # Too few samples for subframe_si_consistency
    few_samples = np.array([1.0, 2.0, 3.0])
    disp_few, valid_few = subframe_si_consistency(
        few_samples, wavelength_m=1550e-9, distance_m=1000.0,
        n_subframes=20, rng=rng,
    )
    print(f"subframe_si_consistency (few samples): dispersion={disp_few:.4f}, "
          f"valid={valid_few.size}")
    assert disp_few == 0.0, f"Too-few-samples should give dispersion=0: {disp_few}"
    print("  [OK]")

    # --- estimate_cn2_dual_moment_v3 self-test ---
    # Fallback: no ToF should give SI-only result
    sigma_i2_val = scintillation_index(samples)
    si_grid = estimate_cn2_from_scintillation(
        sigma_i2_val, wavelength_m=1550e-9, distance_m=1000.0,
    )
    v3_no_tof = estimate_cn2_dual_moment_v3(
        sigma_i2=sigma_i2_val, sigma_tau2_samples=0.0, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
    )
    assert abs(v3_no_tof - si_grid) / max(si_grid, 1e-30) < 1e-6, \
        f"v3 (no ToF) should match SI-only: {v3_no_tof} vs {si_grid}"
    print(f"Dual-moment v3 (no ToF): {v3_no_tof:.3e} (matches SI-only: {si_grid:.3e}) [OK]")

    # Weak turbulence with minimal ToF jitter: should keep w_si close to 1
    # Use pre-computed dispersion = 0 (perfect consistency)
    v3_weak, w_si_weak, disp_weak_val = (
        estimate_cn2_dual_moment_v3(
            sigma_i2=sigma_i2_val, sigma_tau2_samples=0.01, distance_m=1000.0,
            wavelength_m=1550e-9, sampling_rate_hz=1e9,
            dispersion=0.0, cn2_si=si_grid,
            return_diagnostics=True,
        )["cn2"],
        estimate_cn2_dual_moment_v3(
            sigma_i2=sigma_i2_val, sigma_tau2_samples=0.01, distance_m=1000.0,
            wavelength_m=1550e-9, sampling_rate_hz=1e9,
            dispersion=0.0, cn2_si=si_grid,
            return_diagnostics=True,
        )["w_si"],
        estimate_cn2_dual_moment_v3(
            sigma_i2=sigma_i2_val, sigma_tau2_samples=0.01, distance_m=1000.0,
            wavelength_m=1550e-9, sampling_rate_hz=1e9,
            dispersion=0.0, cn2_si=si_grid,
            return_diagnostics=True,
        )["dispersion"],
    )
    print(f"Dual-moment v3 (disp=0): cn2={v3_weak:.3e}, w_si={w_si_weak:.4f}, "
          f"dispersion={disp_weak_val:.4f}")
    assert abs(w_si_weak - 1.0) < 1e-6, f"disp=0 should give w_si=1: {w_si_weak}"

    # High dispersion: w_si should be 0
    v3_high_disp = estimate_cn2_dual_moment_v3(
        sigma_i2=sigma_i2_val, sigma_tau2_samples=1.0, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
        dispersion=1.0, cn2_si=si_grid,
        return_diagnostics=True,
    )
    w_si_high = v3_high_disp["w_si"]
    print(f"Dual-moment v3 (disp=1.0): cn2={v3_high_disp['cn2']:.3e}, "
          f"w_si={w_si_high:.4f}, cn2_tof={v3_high_disp['cn2_tof']:.3e}")
    assert abs(w_si_high) < 1e-6, f"disp=1 should give w_si=0: {w_si_high}"

    # v3 with auto-dispersion (intensity_samples provided)
    v3_auto = estimate_cn2_dual_moment_v3(
        sigma_i2=sigma_i2_val, sigma_tau2_samples=1.0, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
        intensity_samples=samples,
        return_diagnostics=True,
    )
    print(f"Dual-moment v3 (auto-disp): cn2={v3_auto['cn2']:.3e}, "
          f"w_si={v3_auto['w_si']:.4f}, dispersion={v3_auto['dispersion']:.4f}")
    assert "cn2_subframes" in v3_auto, "return_diagnostics should include cn2_subframes"
    print("  [OK]")

    print("All dual-moment v3 self-tests passed.")

    # --- estimate_cn2_dual_moment_v4 self-test ---
    # Weak turbulence (sigma_tau2 below tau_lo2): w_tof=0, pure SI
    v4_weak = estimate_cn2_dual_moment_v4(
        sigma_i2=0.1, sigma_tau2_samples=1e-14, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
        return_diagnostics=True,
    )
    print(f"Dual-moment v4 (weak ToF): cn2={v4_weak['cn2']:.3e}, "
          f"w_tof={v4_weak['w_tof']:.4f}, cn2_si={v4_weak['cn2_si']:.3e}")
    assert abs(v4_weak["w_tof"]) < 1e-6, f"Weak ToF should give w_tof=0: {v4_weak['w_tof']}"
    assert abs(v4_weak["cn2"] - v4_weak["cn2_si"]) / max(v4_weak["cn2_si"], 1e-30) < 1e-6

    # Strong turbulence (sigma_tau2 above tau_hi2): w_tof=1, pure ToF
    v4_strong = estimate_cn2_dual_moment_v4(
        sigma_i2=0.5, sigma_tau2_samples=1e-11, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
        return_diagnostics=True,
    )
    print(f"Dual-moment v4 (strong ToF): cn2={v4_strong['cn2']:.3e}, "
          f"w_tof={v4_strong['w_tof']:.4f}, cn2_tof={v4_strong['cn2_tof']:.3e}")
    assert abs(v4_strong["w_tof"] - 1.0) < 1e-6, f"Strong ToF should give w_tof=1: {v4_strong['w_tof']}"
    assert abs(v4_strong["cn2"] - v4_strong["cn2_tof"]) / max(v4_strong["cn2_tof"], 1e-30) < 1e-6

    # No ToF fallback
    v4_no_tof = estimate_cn2_dual_moment_v4(
        sigma_i2=0.1, sigma_tau2_samples=0.0, distance_m=1000.0,
        wavelength_m=1550e-9, sampling_rate_hz=1e9,
    )
    si_ref = estimate_cn2_from_scintillation(0.1, wavelength_m=1550e-9, distance_m=1000.0)
    assert abs(v4_no_tof - si_ref) / max(si_ref, 1e-30) < 1e-6, "v4 no-ToF should match SI-only"

    print("All dual-moment v4 self-tests passed.")

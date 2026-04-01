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
from src.transmitter.dsss import bits_to_qpsk, dsss_spread, generate_m_sequence
from src.transmitter.mcap import mcap_modulate_subbands


def _out_dir() -> Path:
    return Path(os.environ.get("FSO_OUT_DIR", str(ROOT)))


def _save_plots_enabled() -> bool:
    return os.environ.get("FSO_SAVE_PLOTS", "1") not in {"0", "false", "False"}


def psd_db(x: np.ndarray, eps: float = 1e-15) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    w = np.hanning(n)
    xw = x * w
    spec = np.fft.fftshift(np.fft.fft(xw))
    p = (np.abs(spec) ** 2) / np.sum(w**2)
    f = np.fft.fftshift(np.fft.fftfreq(n, d=1.0))
    return f, 10 * np.log10(p + eps)


def main() -> None:
    cfg = build_default_config()
    rng = np.random.default_rng(cfg.rng_seed)
    bits = rng.integers(0, 2, size=cfg.bits_per_frame, dtype=np.int8)
    qpsk = bits_to_qpsk(bits)
    pn = generate_m_sequence(order=5)
    chips = dsss_spread(qpsk, pn_chips=pn, sf=cfg.sf)
    tx, bands = mcap_modulate_subbands(
        chips=chips,
        num_subbands=cfg.num_subbands,
        sps=cfg.samples_per_symbol,
        alpha=cfg.srrc_rolloff,
        span_symbols=cfg.srrc_span_symbols,
    )

    f, p = psd_db(tx)
    plt.figure(figsize=(7, 4))
    plt.plot(f, p, lw=1.0)
    plt.grid(True, ls="--", alpha=0.5)
    plt.xlabel("Normalized Frequency")
    plt.ylabel("PSD (dB)")
    plt.title("Phase 2: m-CAP Composite Spectrum")
    print("Phase 2 spectrum generated.")
    print(f"TX length={tx.size}, bands={bands.shape}")
    if _save_plots_enabled():
        out_path = _out_dir() / "phase2_mcap_spectrum.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(out_path, dpi=140)
        print(f"Saved plot: {out_path}")
    else:
        print("Plot saving disabled (FSO_SAVE_PLOTS=0).")


if __name__ == "__main__":
    main()

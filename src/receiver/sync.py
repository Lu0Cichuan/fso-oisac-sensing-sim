from __future__ import annotations

import numpy as np


def estimate_frame_offset(rx: np.ndarray, preamble: np.ndarray) -> int:
    corr = np.abs(np.correlate(rx, np.conj(preamble), mode="valid"))
    return int(np.argmax(corr))


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    p = rng.choice([-1, 1], size=64) + 1j * rng.choice([-1, 1], size=64)
    noise = 0.2 * (rng.normal(size=500) + 1j * rng.normal(size=500))
    sig = noise.copy()
    sig[120 : 120 + len(p)] += p
    off = estimate_frame_offset(sig, p)
    print("Estimated offset:", off)

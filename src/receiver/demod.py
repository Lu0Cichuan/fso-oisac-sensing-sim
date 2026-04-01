from __future__ import annotations

import numpy as np


def dsss_despread(chips: np.ndarray, pn: np.ndarray, sf: int) -> np.ndarray:
    n_sym = chips.size // sf
    c = chips[: n_sym * sf].reshape(n_sym, sf)
    return np.mean(c * pn[:sf][None, :], axis=1)


def qpsk_hard_demod(symbols: np.ndarray) -> np.ndarray:
    bits_i = (symbols.real > 0).astype(np.int8)
    bits_q = (symbols.imag > 0).astype(np.int8)
    return np.column_stack([bits_i, bits_q]).reshape(-1)


if __name__ == "__main__":
    rng = np.random.default_rng(13)
    syms = (rng.choice([-1, 1], size=8) + 1j * rng.choice([-1, 1], size=8)) / np.sqrt(2)
    bits = qpsk_hard_demod(syms)
    print("Recovered bits:", bits[:8])

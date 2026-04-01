from __future__ import annotations

import numpy as np


def generate_m_sequence(order: int = 5, taps: tuple[int, int] = (5, 2)) -> np.ndarray:
    """Generate bipolar M-sequence with length 2^order - 1."""
    if order < 2:
        raise ValueError("order must be >= 2")
    state = np.ones(order, dtype=np.int8)
    seq = np.empty(2**order - 1, dtype=np.int8)
    tap_a, tap_b = taps[0] - 1, taps[1] - 1
    for i in range(seq.size):
        out = state[-1]
        fb = state[tap_a] ^ state[tap_b]
        state[1:] = state[:-1]
        state[0] = fb
        seq[i] = out
    return 2 * seq - 1


def bits_to_qpsk(bits: np.ndarray) -> np.ndarray:
    if bits.size % 2 != 0:
        raise ValueError("QPSK mapping requires even number of bits.")
    b = bits.reshape(-1, 2)
    i = 2 * b[:, 0] - 1
    q = 2 * b[:, 1] - 1
    return (i + 1j * q) / np.sqrt(2.0)


def dsss_spread(qpsk_symbols: np.ndarray, pn_chips: np.ndarray, sf: int) -> np.ndarray:
    if pn_chips.size < sf:
        raise ValueError("PN sequence length must be >= spreading factor.")
    pn = pn_chips[:sf]
    return (qpsk_symbols[:, None] * pn[None, :]).reshape(-1)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=16, dtype=np.int8)
    syms = bits_to_qpsk(bits)
    pn = generate_m_sequence(order=5)
    chips = dsss_spread(syms, pn, sf=15)
    print("Input bits:", bits[:8])
    print("QPSK symbols:", syms[:4])
    print("Spread chips shape:", chips.shape)

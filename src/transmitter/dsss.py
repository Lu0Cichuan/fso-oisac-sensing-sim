from __future__ import annotations

import numpy as np

# Primitive feedback taps for M-sequence generators up to order 6.
# Each entry is (order, (tap_a, tap_b)) following generate_m_sequence convention.
M_SEQUENCE_TAPS: dict[int, tuple[int, int]] = {
    2: (2, 1),
    3: (3, 1),
    4: (4, 1),
    5: (5, 2),
    6: (6, 1),
}

# Mapping from spreading factor to required M-sequence order.
# M-sequence length = 2^order - 1 must be >= SF.
SF_TO_M_ORDER: dict[int, int] = {
    1: 2,
    3: 2,
    7: 3,
    15: 4,
    31: 5,
    63: 6,
}


def generate_m_sequence(order: int = 5, taps: tuple[int, int] | None = None) -> np.ndarray:
    """Generate bipolar M-sequence with length 2^order - 1.

    If taps is None, uses the primitive polynomial from M_SEQUENCE_TAPS for the given order.
    """
    if order < 2:
        raise ValueError("order must be >= 2")
    if taps is None:
        if order not in M_SEQUENCE_TAPS:
            raise ValueError(f"No predefined taps for order={order}. Available orders: {sorted(M_SEQUENCE_TAPS)}")
        taps = M_SEQUENCE_TAPS[order]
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


def generate_m_sequence_by_sf(sf: int) -> np.ndarray:
    """Generate an M-sequence appropriate for the given spreading factor.

    Maps SF → M-sequence order via SF_TO_M_ORDER table, then generates
    the corresponding bipolar sequence with the correct primitive taps.
    """
    if sf not in SF_TO_M_ORDER:
        raise ValueError(f"Unsupported SF={sf}. Supported values: {sorted(SF_TO_M_ORDER)}")
    return generate_m_sequence(order=SF_TO_M_ORDER[sf])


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

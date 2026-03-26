"""Stribeck conditional-friction diagnostics.

Ported from kk-inference (early_exit.py): friction_factor, effective_rank_ratio,
collapse_confidence.  These quantify the state of the cochlear K-K decomposition
in the Stribeck framework (stick vs slip regime).
"""

import numpy as np


def friction_factor(accumulated_chi_p: float, a0: float) -> float:
    """RAR fidelity bound: smooth stick-to-slip interpolation.

    Returns a value in [0, 1].  Near zero when |accumulated_chi_p| << a0
    (stick regime — spectral structure still forming), approaches 1 when
    |accumulated_chi_p| >> a0 (slip regime — stable response).
    """
    if a0 <= 0:
        return 1.0
    ratio = abs(accumulated_chi_p) / a0
    return 1.0 - float(np.exp(-np.sqrt(ratio)))


def rank_ratio(chi_prime_window: np.ndarray) -> float:
    """Rank-1 detection: sigma_1 / sigma_2 of chi' window.

    A high ratio means nearly all variance is along one direction —
    the response has committed.  Uses Hankel embedding for 1-D signals.

    Returns inf when effectively rank 1.
    """
    n = len(chi_prime_window)
    if n < 4:
        return 0.0
    w = max(n // 2, 2)
    rows = n - w + 1
    H = np.empty((rows, w), dtype=np.float64)
    for i in range(rows):
        H[i] = chi_prime_window[i : i + w]
    s = np.linalg.svd(H, compute_uv=False)
    if len(s) < 2 or s[1] < 1e-12:
        return float("inf")
    return float(s[0] / s[1])


def collapse_confidence(chi_prime_window: np.ndarray) -> float:
    """Collapse timescale: graded confidence from settling speed.

    Estimates epsilon from variance decay of the chi' window.  If
    variance is shrinking fast, the system is deep inside a mode
    (high confidence).

    Returns a value in [0, 1] where 1 = fully settled.
    """
    n = len(chi_prime_window)
    if n < 4:
        return 0.0
    half = n // 2
    var_early = np.var(chi_prime_window[:half]) + 1e-12
    var_late = np.var(chi_prime_window[half:]) + 1e-12
    ratio = var_late / var_early
    if ratio >= 1.0:
        return 0.0
    return float(1.0 - np.sqrt(ratio))

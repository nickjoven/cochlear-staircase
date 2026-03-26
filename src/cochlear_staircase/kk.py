"""K-K decomposition for cochlear DPOAE spectra.

Ported from kk-inference (hilbert.py, kk_vibration.py), adapted for sparse
clinical DPOAE data interpolated onto a uniform log-frequency grid.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import hilbert as scipy_hilbert
from scipy.stats import pearsonr

from .types import DPOAEMeasurement, CochlearKKDecomposition


def discrete_hilbert_transform(signal: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute the discrete Hilbert transform along the given axis.

    Uses scipy.signal.hilbert (DFT-based analytic signal); returns the
    imaginary part, which is the Hilbert transform.

    The input signal is linearly detrended before the transform to reduce
    edge effects, then the trend's Hilbert contribution is added back.
    """
    n = signal.shape[axis]
    t = np.linspace(0, 1, n)

    shape = [1] * signal.ndim
    shape[axis] = n
    t_bc = t.reshape(shape)

    mean_t = 0.5
    mean_s = np.mean(signal, axis=axis, keepdims=True)
    cov_ts = np.mean((t_bc - mean_t) * (signal - mean_s), axis=axis, keepdims=True)
    var_t = np.mean((t_bc - mean_t) ** 2)
    slope = cov_ts / var_t if var_t > 0 else 0
    intercept = mean_s - slope * mean_t

    detrended = signal - (intercept + slope * t_bc)

    n_padded = 2 ** int(np.ceil(np.log2(max(n, 2))))
    analytic = scipy_hilbert(detrended, N=n_padded, axis=axis)

    slices = [slice(None)] * signal.ndim
    slices[axis] = slice(0, n)
    ht_detrended = np.imag(analytic[tuple(slices)])

    return ht_detrended


def interpolate_dpoae(
    measurement: DPOAEMeasurement,
    n_points: int = 128,
    f_min_hz: float = 500.0,
    f_max_hz: float = 10000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate sparse DPOAE onto uniform log-frequency grid.

    Clinical DPOAE has 6-12 points.  Cubic spline in log-frequency space
    to n_points for Hilbert transform.  Log-freq because cochlear tonotopy
    is logarithmic.

    Args:
        measurement: raw DPOAE data.
        n_points: number of interpolation points.
        f_min_hz: lower frequency bound.
        f_max_hz: upper frequency bound.

    Returns:
        (log_freqs, dp_interp) — frequency grid in Hz and interpolated
        DPOAE amplitude in dB.
    """
    f2 = measurement.f2_hz
    dp = measurement.dp_amplitude_db

    # Clamp to available range
    f_min_hz = max(f_min_hz, f2.min())
    f_max_hz = min(f_max_hz, f2.max())

    log_f2 = np.log2(f2)
    log_grid = np.linspace(np.log2(f_min_hz), np.log2(f_max_hz), n_points)

    cs = CubicSpline(log_f2, dp, extrapolate=False)
    dp_interp = cs(log_grid)

    # Fill any NaN from extrapolation with nearest value
    nans = np.isnan(dp_interp)
    if nans.any():
        dp_interp[nans] = np.interp(
            log_grid[nans], log_grid[~nans], dp_interp[~nans]
        )

    freqs_hz = 2.0 ** log_grid
    return freqs_hz, dp_interp


def cochlear_kk_decomposition(
    measurement: DPOAEMeasurement,
    n_points: int = 128,
) -> CochlearKKDecomposition:
    """Full K-K decomposition of DPOAE data.

    Treats the DPOAE amplitude in dB as a causal response on the
    log-frequency axis.  The dispersive channel is the spectral gradient;
    the dissipative channel is predicted via Hilbert transform.

    Args:
        measurement: raw DPOAE data.
        n_points: interpolation grid size.

    Returns:
        CochlearKKDecomposition with all fields populated.
    """
    freqs, dp_interp = interpolate_dpoae(measurement, n_points)

    # chi' = spectral gradient (dispersive channel)
    chi_p = np.diff(dp_interp)

    # Normalize
    mu = chi_p.mean()
    std = chi_p.std()
    if std < 1e-10:
        std = 1.0
    chi_p_norm = (chi_p - mu) / std

    # K-K prediction: Hilbert transform of dispersive channel
    chi_dp_pred = discrete_hilbert_transform(chi_p_norm)

    # Actual dissipative channel: spectral curvature (second derivative)
    chi_dp_actual = -np.diff(dp_interp, n=2)
    chi_dp_actual = np.concatenate([[0], chi_dp_actual])
    mu2 = chi_dp_actual.mean()
    std2 = chi_dp_actual.std()
    if std2 < 1e-10:
        std2 = 1.0
    chi_dp_norm = (chi_dp_actual - mu2) / std2

    # Correlation
    n = min(len(chi_dp_norm), len(chi_dp_pred))
    if n >= 4 and np.std(chi_dp_pred[:n]) > 1e-10:
        r, p = pearsonr(chi_dp_norm[:n], chi_dp_pred[:n])
    else:
        r, p = 0.0, 1.0

    # Residual map
    residual = np.abs(chi_dp_norm[:n] - chi_dp_pred[:n])

    return CochlearKKDecomposition(
        log_freqs=freqs[1:],  # one shorter due to diff
        chi_prime=chi_p,
        chi_double_prime=chi_dp_pred,
        chi_dp_actual=chi_dp_norm[:n],
        correlation=float(r),
        p_value=float(p),
        residual_map=residual,
    )

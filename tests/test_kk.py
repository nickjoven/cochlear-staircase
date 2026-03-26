"""Tests for K-K decomposition."""

import numpy as np
import pytest

from cochlear_staircase.kk import (
    discrete_hilbert_transform,
    interpolate_dpoae,
    cochlear_kk_decomposition,
)


def test_hilbert_sine():
    """Hilbert transform of cos should approximate sin."""
    n = 128
    t = np.linspace(0, 4 * np.pi, n, endpoint=False)
    signal = np.cos(t)
    ht = discrete_hilbert_transform(signal)
    # HT of cos(t) = sin(t), check interior (avoid edge effects)
    interior = slice(n // 4, 3 * n // 4)
    corr = np.corrcoef(ht[interior], np.sin(t[interior]))[0, 1]
    assert corr > 0.95


def test_hilbert_constant():
    """Hilbert transform of constant should be near zero."""
    signal = np.ones(64)
    ht = discrete_hilbert_transform(signal)
    assert np.max(np.abs(ht)) < 0.1


def test_interpolate_dpoae(mild_loss_dpoae):
    freqs, dp = interpolate_dpoae(mild_loss_dpoae, n_points=128)
    assert len(freqs) == 128
    assert len(dp) == 128
    assert not np.any(np.isnan(dp))
    # Frequencies should be monotonically increasing
    assert np.all(np.diff(freqs) > 0)


def test_kk_decomposition_normal(normal_dpoae):
    decomp = cochlear_kk_decomposition(normal_dpoae)
    assert decomp.correlation is not None
    assert len(decomp.chi_prime) > 0
    assert len(decomp.chi_double_prime) > 0
    assert len(decomp.residual_map) > 0


def test_kk_decomposition_loss(noise_induced_dpoae):
    decomp = cochlear_kk_decomposition(noise_induced_dpoae)
    # Noise-induced loss breaks causality → lower correlation expected
    # (but we just check it runs and returns valid values)
    assert -1.0 <= decomp.correlation <= 1.0
    assert decomp.p_value >= 0

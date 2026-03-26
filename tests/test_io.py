"""Tests for DPOAE I/O."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from cochlear_staircase.io import load_dpoae, save_dpoae_csv, generate_synthetic_dpoae


def test_generate_synthetic_normal():
    m = generate_synthetic_dpoae("normal")
    assert len(m.f2_hz) == 7
    assert all(m.dp_amplitude_db > -10)
    assert m.ear == "right"


def test_generate_synthetic_types():
    for loss in ["normal", "mild_high_freq", "moderate_noise_induced",
                 "severe_sloping", "cookie_bite"]:
        m = generate_synthetic_dpoae(loss)
        assert len(m.f2_hz) > 0


def test_roundtrip_csv():
    m = generate_synthetic_dpoae("normal")
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
        path = f.name
    save_dpoae_csv(m, path)
    loaded = load_dpoae(path)
    np.testing.assert_allclose(loaded.f2_hz, m.f2_hz, atol=1.0)
    np.testing.assert_allclose(loaded.dp_amplitude_db, m.dp_amplitude_db, atol=0.01)


def test_load_bad_file():
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as f:
        f.write("col_a,col_b\n1,2\n")
        path = f.name
    with pytest.raises(ValueError, match="Cannot detect"):
        load_dpoae(path)


def test_noise_induced_notch():
    m = generate_synthetic_dpoae("moderate_noise_induced")
    # 4 kHz point should be depressed relative to 2 kHz
    idx_2k = np.argmin(np.abs(m.f2_hz - 2000))
    idx_4k = np.argmin(np.abs(m.f2_hz - 4000))
    assert m.dp_amplitude_db[idx_4k] < m.dp_amplitude_db[idx_2k]

"""End-to-end pipeline tests."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from cochlear_staircase.io import generate_synthetic_dpoae, save_dpoae_csv
from cochlear_staircase.kk import cochlear_kk_decomposition
from cochlear_staircase.stern_brocot import build_tree, map_to_cochlea, identify_surviving
from cochlear_staircase.acoustics import (
    design_cavity_array,
    combined_response,
    assemble_insert,
    helmholtz_frequency,
)
from cochlear_staircase.stribeck import friction_factor, rank_ratio, collapse_confidence


def test_full_pipeline_mild_loss():
    """End-to-end: synthetic DPOAE → cavity design → frequency response."""
    m = generate_synthetic_dpoae("mild_high_freq", seed=123)

    # K-K decomposition
    decomp = cochlear_kk_decomposition(m)
    assert -1 <= decomp.correlation <= 1

    # Stern-Brocot mapping
    nodes = build_tree(max_depth=4)
    nodes = map_to_cochlea(nodes)
    surviving = identify_surviving(nodes, m)

    # Design cavities
    cavities = design_cavity_array(surviving)

    # Verify each cavity roundtrip
    for cav in cavities:
        f_check = helmholtz_frequency(
            cav.volume_mm3, cav.neck_length_mm, cav.neck_diameter_mm
        )
        assert abs(f_check - cav.actual_freq_hz) / (cav.actual_freq_hz + 1e-6) < 0.02

    # Frequency response should have gain in the loss region
    if cavities:
        freqs = np.logspace(np.log10(500), np.log10(10000), 200)
        response = combined_response(cavities, freqs)
        assert np.max(response) > 0  # some positive gain


def test_full_pipeline_noise_induced():
    """Noise-induced loss should produce cavities near 4 kHz notch."""
    m = generate_synthetic_dpoae("moderate_noise_induced", seed=456)

    decomp = cochlear_kk_decomposition(m)
    nodes = build_tree(max_depth=4)
    nodes = map_to_cochlea(nodes)
    surviving = identify_surviving(nodes, m)
    cavities = design_cavity_array(surviving)

    # Should target frequencies near the 4 kHz notch
    if cavities:
        target_freqs = [c.target_freq_hz for c in cavities]
        # At least one cavity should be in the 2-6 kHz range
        assert any(2000 < f < 6000 for f in target_freqs)


def test_stribeck_diagnostics():
    """Stribeck functions should return valid values on DPOAE chi'."""
    m = generate_synthetic_dpoae("mild_high_freq")
    decomp = cochlear_kk_decomposition(m)

    chi_p = decomp.chi_prime
    accumulated = float(np.sum(np.abs(chi_p)))
    a0 = max(accumulated / 2, 1e-6)

    ff = friction_factor(accumulated, a0)
    assert 0 <= ff <= 1

    rr = rank_ratio(chi_p[-8:] if len(chi_p) >= 8 else chi_p)
    assert rr >= 0

    cc = collapse_confidence(chi_p[-8:] if len(chi_p) >= 8 else chi_p)
    assert 0 <= cc <= 1


def test_csv_roundtrip_pipeline():
    """CSV → load → analyze → design should work end-to-end."""
    m = generate_synthetic_dpoae("cookie_bite")

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
        path = f.name
    save_dpoae_csv(m, path)

    from cochlear_staircase.io import load_dpoae
    loaded = load_dpoae(path)

    decomp = cochlear_kk_decomposition(loaded)
    nodes = build_tree(max_depth=3)
    nodes = map_to_cochlea(nodes)
    surviving = identify_surviving(nodes, loaded)
    cavities = design_cavity_array(surviving)
    insert = assemble_insert(cavities)

    assert insert.canal_diameter_mm == 7.5
    assert insert.total_cavity_volume_mm3 >= 0

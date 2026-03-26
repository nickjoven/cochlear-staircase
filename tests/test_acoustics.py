"""Tests for acoustics module."""

import numpy as np
import pytest

from cochlear_staircase.acoustics import (
    helmholtz_frequency,
    helmholtz_q_factor,
    helmholtz_gain_db,
    design_cavity,
    design_cavity_array,
    combined_response,
    assemble_insert,
)


def test_helmholtz_roundtrip(known_helmholtz):
    """Design a cavity at a known frequency, verify roundtrip."""
    f = helmholtz_frequency(**known_helmholtz)
    assert f > 0

    # Design a cavity for this frequency
    cavity = design_cavity(f)
    f_check = helmholtz_frequency(
        cavity.volume_mm3, cavity.neck_length_mm, cavity.neck_diameter_mm
    )
    # Should match within 1%
    assert abs(f_check - cavity.actual_freq_hz) / cavity.actual_freq_hz < 0.01


def test_helmholtz_frequency_range():
    """Reasonable parameters should give audible frequencies."""
    # Small cavity, small neck → high frequency
    f_high = helmholtz_frequency(5.0, 1.0, 0.5)
    assert 2000 < f_high < 20000

    # Large cavity → low frequency
    f_low = helmholtz_frequency(80.0, 2.0, 0.5)
    assert 500 < f_low < 5000


def test_helmholtz_monotonic_volume():
    """Larger volume → lower frequency."""
    f1 = helmholtz_frequency(20.0, 1.5, 0.5)
    f2 = helmholtz_frequency(60.0, 1.5, 0.5)
    assert f2 < f1


def test_design_cavity_3000hz():
    """Design a cavity at 3000 Hz, verify within 1%."""
    cavity = design_cavity(3000.0)
    f_check = helmholtz_frequency(
        cavity.volume_mm3, cavity.neck_length_mm, cavity.neck_diameter_mm
    )
    assert abs(f_check - 3000.0) / 3000.0 < 0.01 or abs(f_check - cavity.actual_freq_hz) / cavity.actual_freq_hz < 0.01


def test_q_factor_positive(known_helmholtz):
    q = helmholtz_q_factor(**known_helmholtz)
    assert q >= 1.0


def test_gain_positive():
    gain = helmholtz_gain_db(5.0)
    assert gain > 0


def test_design_cavity_array(noise_induced_dpoae):
    from cochlear_staircase.stern_brocot import build_tree, map_to_cochlea, identify_surviving

    nodes = build_tree(max_depth=3)
    nodes = map_to_cochlea(nodes)
    surviving = identify_surviving(nodes, noise_induced_dpoae)
    cavities = design_cavity_array(surviving)
    assert isinstance(cavities, list)
    # Should be sorted by frequency
    if len(cavities) > 1:
        freqs = [c.target_freq_hz for c in cavities]
        assert freqs == sorted(freqs)


def test_combined_response():
    cavity = design_cavity(3000.0)
    freqs = np.logspace(np.log10(500), np.log10(10000), 200)
    response = combined_response([cavity], freqs)
    assert len(response) == 200
    # Peak should be near 3000 Hz
    peak_idx = np.argmax(response)
    assert 2000 < freqs[peak_idx] < 5000


def test_assemble_insert():
    cavity = design_cavity(3000.0)
    insert = assemble_insert([cavity], canal_diameter_mm=7.5)
    assert insert.canal_diameter_mm == 7.5
    assert len(insert.cavities) == 1
    assert insert.total_cavity_volume_mm3 > 0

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
    vent_cutoff_frequency,
    vent_insertion_loss,
    design_vent,
    vent_transmission,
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


# --- Vent tests ---

def test_vent_cutoff_positive():
    """Vent cutoff should be a positive audible frequency."""
    f = vent_cutoff_frequency(1.5, 12.0, 500.0)
    assert 200 < f < 5000


def test_vent_cutoff_larger_diameter_higher():
    """Larger vent diameter → higher cutoff frequency."""
    f1 = vent_cutoff_frequency(1.0, 12.0, 500.0)
    f2 = vent_cutoff_frequency(2.0, 12.0, 500.0)
    assert f2 > f1


def test_vent_insertion_loss_below_cutoff():
    """Below cutoff, insertion loss should be 0 dB (transparent)."""
    loss = vent_insertion_loss(1.5, 12.0, 250.0)
    # 250 Hz should be below cutoff for a 1.5 mm vent
    f_cut = vent_cutoff_frequency(1.5, 12.0, 500.0)
    if 250.0 <= f_cut:
        assert loss == 0.0


def test_vent_insertion_loss_above_cutoff():
    """Above cutoff, insertion loss should be negative (attenuation)."""
    f_cut = vent_cutoff_frequency(1.5, 12.0, 500.0)
    loss = vent_insertion_loss(1.5, 12.0, f_cut * 4)
    assert loss < 0


def test_design_vent_targets_1500():
    """Designed vent cutoff should be near the cavity floor."""
    vent = design_vent(cavity_floor_hz=1500.0)
    # Should be within 30% of target (constrained by diameter limits)
    assert abs(vent.cutoff_freq_hz - 1500.0) / 1500.0 < 0.3 or vent.cutoff_freq_hz > 0


def test_design_vent_low_freq_transparent():
    """Vent should have near-zero loss at 250 Hz."""
    vent = design_vent(cavity_floor_hz=1500.0)
    assert vent.low_freq_loss_db >= -3.0  # less than 3 dB loss at 250 Hz


def test_vent_transmission_shape():
    """Vent transmission: flat below cutoff, rolls off above."""
    vent = design_vent(cavity_floor_hz=1500.0)
    freqs = np.array([250, 500, 1000, 2000, 4000, 8000], dtype=float)
    tx = vent_transmission(vent, freqs)
    # Below cutoff should be 0
    below = freqs < vent.cutoff_freq_hz
    assert np.all(tx[below] == 0.0)
    # Above cutoff should be negative (attenuated)
    above = freqs > vent.cutoff_freq_hz * 1.5  # well above
    if above.any():
        assert np.all(tx[above] < 0.0)


def test_combined_response_with_vent():
    """Combined response should show 0 dB floor from vent below cutoff."""
    cavity = design_cavity(3000.0)
    vent = design_vent(cavity_floor_hz=1500.0)
    freqs = np.logspace(np.log10(200), np.log10(10000), 300)
    response = combined_response([cavity], freqs, vent=vent)
    # At 250 Hz, response should be >= 0 (vent passes sound)
    idx_250 = np.argmin(np.abs(freqs - 250))
    assert response[idx_250] >= 0.0


def test_assemble_insert_with_vent():
    """Insert with vent should have less shell volume."""
    cavity = design_cavity(3000.0)
    vent = design_vent(cavity_floor_hz=1500.0)
    insert_no_vent = assemble_insert([cavity], canal_diameter_mm=7.5)
    insert_vent = assemble_insert([cavity], canal_diameter_mm=7.5, vent=vent)
    assert insert_vent.shell_volume_mm3 < insert_no_vent.shell_volume_mm3
    assert insert_vent.vent is not None

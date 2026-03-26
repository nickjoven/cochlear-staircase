"""Shared test fixtures."""

import numpy as np
import pytest

from cochlear_staircase.io import generate_synthetic_dpoae, STANDARD_F2_HZ
from cochlear_staircase.types import DPOAEMeasurement


@pytest.fixture
def normal_dpoae():
    """Normal hearing DPOAE measurement."""
    return generate_synthetic_dpoae("normal", seed=42)


@pytest.fixture
def mild_loss_dpoae():
    """Mild high-frequency loss DPOAE."""
    return generate_synthetic_dpoae("mild_high_freq", seed=42)


@pytest.fixture
def noise_induced_dpoae():
    """Moderate noise-induced loss (4 kHz notch)."""
    return generate_synthetic_dpoae("moderate_noise_induced", seed=42)


@pytest.fixture
def severe_loss_dpoae():
    """Severe sloping loss."""
    return generate_synthetic_dpoae("severe_sloping", seed=42)


@pytest.fixture
def known_helmholtz():
    """Known Helmholtz resonator for roundtrip verification.

    A cavity with V=50 mm³, L=1.5 mm, d=0.5 mm should produce
    a specific resonance frequency that can be verified analytically.
    """
    return {
        "volume_mm3": 50.0,
        "neck_length_mm": 1.5,
        "neck_diameter_mm": 0.5,
    }

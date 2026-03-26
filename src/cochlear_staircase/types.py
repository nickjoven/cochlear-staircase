"""Domain types for cochlear staircase analysis."""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class DPOAEMeasurement:
    """Raw DPOAE clinical measurement.

    Attributes:
        f2_hz: f2 stimulus frequencies in Hz (the standard DPOAE x-axis).
        dp_amplitude_db: DPOAE amplitude in dB SPL at each f2.
        noise_floor_db: noise floor in dB SPL at each f2.
        snr_db: signal-to-noise ratio at each f2.
        ear: "left" or "right".
        patient_id: optional identifier.
    """

    f2_hz: np.ndarray
    dp_amplitude_db: np.ndarray
    noise_floor_db: np.ndarray
    snr_db: np.ndarray
    ear: str = "right"
    patient_id: str = ""


@dataclass
class CochlearKKDecomposition:
    """K-K decomposition of an interpolated DPOAE spectrum.

    The DPOAE amplitude in dB is treated as a causal response on the
    log-frequency axis (cochlear tonotopy is logarithmic).

    Attributes:
        log_freqs: log-spaced frequency grid (Hz).
        chi_prime: dispersive channel — per-bin gradient of DPOAE amplitude.
        chi_double_prime: dissipative channel — Hilbert transform of chi'.
        chi_dp_actual: measured dissipative channel (spectral curvature).
        correlation: Pearson r between predicted and actual chi''.
        p_value: p-value for the correlation.
        residual_map: |chi'' - H[chi']| at each frequency bin.
    """

    log_freqs: np.ndarray
    chi_prime: np.ndarray
    chi_double_prime: np.ndarray
    chi_dp_actual: np.ndarray
    correlation: float
    p_value: float
    residual_map: np.ndarray


@dataclass
class SternBrocotNode:
    """A node in the Stern-Brocot tree mapped to cochlear position.

    Attributes:
        p: numerator of the fraction p/q.
        q: denominator of the fraction p/q.
        freq_hz: cochlear frequency this node maps to.
        depth: depth in the Stern-Brocot tree (root mediants are depth 1).
        parent_left: (p, q) of the left parent fraction.
        parent_right: (p, q) of the right parent fraction.
    """

    p: int
    q: int
    freq_hz: float
    depth: int
    parent_left: tuple[int, int]
    parent_right: tuple[int, int]


@dataclass
class SurvivingMediants:
    """Surviving functional hair cells identified via DPOAE.

    Attributes:
        nodes: Stern-Brocot nodes that are alive (DPOAE above threshold).
        dead_nodes: nodes below threshold (hair cell loss).
        target_freqs_hz: frequencies where passive gain is needed.
        target_gains_db: estimated gain deficit at each target frequency.
        threshold_db: SNR threshold used for alive/dead classification.
    """

    nodes: list[SternBrocotNode]
    dead_nodes: list[SternBrocotNode]
    target_freqs_hz: np.ndarray
    target_gains_db: np.ndarray
    threshold_db: float


@dataclass
class HelmholtzCavity:
    """A single Helmholtz resonator cavity in the insert.

    Attributes:
        target_freq_hz: design resonance frequency.
        actual_freq_hz: realized frequency after constraints.
        volume_mm3: cavity volume in mm^3.
        neck_length_mm: neck length in mm.
        neck_diameter_mm: neck diameter in mm.
        gain_db: predicted gain at resonance.
        q_factor: quality factor of the resonator.
    """

    target_freq_hz: float
    actual_freq_hz: float
    volume_mm3: float
    neck_length_mm: float
    neck_diameter_mm: float
    gain_db: float
    q_factor: float


@dataclass
class VentSpec:
    """Open-fit vent specification.

    The vent is a through-bore that lets low frequencies pass naturally,
    avoiding the need for electronic amplification below the cavity floor.
    It acts as an acoustic high-pass on the occlusion effect and a
    low-pass for natural sound transmission.

    Attributes:
        diameter_mm: vent bore diameter.
        length_mm: vent length (= insert length).
        cutoff_freq_hz: -3 dB crossover frequency — below this,
            natural sound dominates; above, cavities take over.
        low_freq_loss_db: estimated insertion loss at 250 Hz
            (should be near 0 for a well-sized vent).
    """

    diameter_mm: float
    length_mm: float
    cutoff_freq_hz: float
    low_freq_loss_db: float


@dataclass
class InsertGeometry:
    """Complete hearing aid insert geometry.

    Attributes:
        ear: "left" or "right".
        canal_diameter_mm: ear canal diameter.
        insert_length_mm: total insert length.
        wall_thickness_mm: shell wall thickness.
        bore_diameter_mm: sound bore diameter.
        cavities: list of Helmholtz cavities.
        vent: open-fit vent specification (None = fully occluding).
        total_cavity_volume_mm3: sum of all cavity volumes.
        shell_volume_mm3: volume of the outer shell.
    """

    ear: str
    canal_diameter_mm: float
    insert_length_mm: float = 12.0
    wall_thickness_mm: float = 0.4
    bore_diameter_mm: float = 2.0
    cavities: list[HelmholtzCavity] = field(default_factory=list)
    vent: Optional[VentSpec] = None
    total_cavity_volume_mm3: float = 0.0
    shell_volume_mm3: float = 0.0

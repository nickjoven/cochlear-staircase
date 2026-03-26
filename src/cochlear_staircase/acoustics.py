"""Helmholtz resonator physics and cavity design.

Designs passive resonator cavities for hearing aid inserts.  Given target
frequencies and gains from the Stern-Brocot analysis, solves the inverse
problem: find cavity geometry (V, L, d) that produces the desired resonance
within fabrication and volume constraints.
"""

import numpy as np
from scipy.optimize import minimize_scalar

from .types import HelmholtzCavity, InsertGeometry, SurvivingMediants, VentSpec

# Speed of sound in air at body temperature (37°C), m/s
C_AIR = 353.0

# Fabrication constraints
MIN_NECK_DIAMETER_MM = 0.5   # SLA print resolution + viscous loss floor
MAX_CAVITY_VOLUME_MM3 = 80.0  # fit in ear canal
MIN_WALL_THICKNESS_MM = 0.4   # structural integrity
TOTAL_INSERT_VOLUME_MM3 = 1100.0  # approximate canal volume
SHELL_AND_BORE_VOLUME_MM3 = 700.0  # shell + bore + margins


def helmholtz_frequency(volume_mm3: float, neck_length_mm: float, neck_diameter_mm: float) -> float:
    """Compute resonance frequency of a Helmholtz resonator.

    f = (c / 2π) × √(A / (V × L_eff))

    where L_eff = L + 1.7r (end correction for unflanged tube).

    Args:
        volume_mm3: cavity volume in mm³.
        neck_length_mm: neck tube length in mm.
        neck_diameter_mm: neck tube diameter in mm.

    Returns:
        Resonance frequency in Hz.
    """
    # Convert to meters
    V = volume_mm3 * 1e-9   # mm³ → m³
    L = neck_length_mm * 1e-3
    r = (neck_diameter_mm / 2) * 1e-3
    A = np.pi * r ** 2

    L_eff = L + 1.7 * r  # end correction

    if V <= 0 or L_eff <= 0 or A <= 0:
        return 0.0

    f = (C_AIR / (2 * np.pi)) * np.sqrt(A / (V * L_eff))
    return float(f)


def helmholtz_q_factor(volume_mm3: float, neck_length_mm: float, neck_diameter_mm: float) -> float:
    """Estimate Q factor of a Helmholtz resonator.

    Approximate Q from radiation resistance and viscous losses in the neck.
    For small resonators in the ear canal, Q is typically 3-10.
    """
    r_mm = neck_diameter_mm / 2
    r_m = r_mm * 1e-3
    L_m = neck_length_mm * 1e-3
    V_m3 = volume_mm3 * 1e-9

    f = helmholtz_frequency(volume_mm3, neck_length_mm, neck_diameter_mm)
    if f <= 0:
        return 1.0

    omega = 2 * np.pi * f
    A = np.pi * r_m ** 2
    L_eff = L_m + 1.7 * r_m

    # Radiation resistance (unflanged tube)
    R_rad = 0.25 * omega ** 2 / (np.pi * C_AIR)

    # Viscous resistance in neck (Poiseuille)
    mu_air = 1.8e-5  # dynamic viscosity of air, Pa·s
    R_visc = 8 * mu_air * L_eff / (np.pi * r_m ** 4) if r_m > 0 else 1e6

    # Acoustic mass
    M_a = 1.2 * L_eff / A  # rho_air * L_eff / A

    R_total = R_rad + R_visc
    if R_total <= 0:
        return 10.0

    Q = omega * M_a / R_total
    return float(max(1.0, min(Q, 50.0)))


def helmholtz_gain_db(q_factor: float) -> float:
    """Estimated gain at resonance from Q factor.

    A Helmholtz resonator provides approximately 20·log10(Q) dB of
    pressure gain at resonance.  Capped at realistic values for
    ear canal inserts.
    """
    gain = 20.0 * np.log10(max(q_factor, 1.0))
    return float(min(gain, 20.0))


def design_cavity(
    target_freq_hz: float,
    max_volume_mm3: float = MAX_CAVITY_VOLUME_MM3,
) -> HelmholtzCavity:
    """Design a single Helmholtz cavity for a target frequency.

    Solves the inverse problem: given target f, find (V, L, d) that
    minimizes |f_actual - f_target| subject to fabrication constraints.

    Strategy: fix neck diameter at minimum (maximize Q), then sweep
    volume to find the best match.

    Args:
        target_freq_hz: desired resonance frequency.
        max_volume_mm3: maximum allowed cavity volume.

    Returns:
        HelmholtzCavity with optimized geometry.
    """
    # Minimum viable frequency with maximum volume
    min_f = helmholtz_frequency(max_volume_mm3, 2.0, MIN_NECK_DIAMETER_MM)

    if target_freq_hz < min_f:
        # Can't reach this frequency — use maximum volume
        neck_d = MIN_NECK_DIAMETER_MM
        neck_l = 2.0
        vol = max_volume_mm3
    else:
        neck_d = MIN_NECK_DIAMETER_MM
        neck_l = 1.5  # reasonable default neck length

        # Solve for volume: f = (c/2π)√(A/(V·L_eff))
        # V = A / (L_eff · (2πf/c)²)
        r_m = (neck_d / 2) * 1e-3
        A = np.pi * r_m ** 2
        L_eff = neck_l * 1e-3 + 1.7 * r_m
        omega_target = 2 * np.pi * target_freq_hz

        V_m3 = A / (L_eff * (omega_target / C_AIR) ** 2)
        vol = V_m3 * 1e9  # m³ → mm³

        # Clamp volume
        vol = max(1.0, min(vol, max_volume_mm3))

        # If volume too small, increase neck diameter
        if vol < 1.0:
            # Try larger neck
            def freq_error(d_mm):
                return abs(helmholtz_frequency(1.0, neck_l, d_mm) - target_freq_hz)
            result = minimize_scalar(freq_error, bounds=(MIN_NECK_DIAMETER_MM, 3.0), method="bounded")
            neck_d = result.x
            vol = 1.0

    actual_f = helmholtz_frequency(vol, neck_l, neck_d)
    q = helmholtz_q_factor(vol, neck_l, neck_d)
    gain = helmholtz_gain_db(q)

    return HelmholtzCavity(
        target_freq_hz=target_freq_hz,
        actual_freq_hz=actual_f,
        volume_mm3=vol,
        neck_length_mm=neck_l,
        neck_diameter_mm=neck_d,
        gain_db=gain,
        q_factor=q,
    )


def design_cavity_array(
    surviving: SurvivingMediants,
    max_cavities: int = 6,
    total_volume_budget_mm3: float = 400.0,
) -> list[HelmholtzCavity]:
    """Design an array of Helmholtz cavities for the hearing loss profile.

    Selects the most important target frequencies (highest gain deficit)
    and designs cavities within the volume budget.

    Args:
        surviving: SurvivingMediants with target frequencies and gains.
        max_cavities: maximum number of cavities.
        total_volume_budget_mm3: total volume available for all cavities.

    Returns:
        List of HelmholtzCavity, sorted by frequency.
    """
    if len(surviving.target_freqs_hz) == 0:
        return []

    # Sort by gain deficit (most needed first)
    order = np.argsort(-surviving.target_gains_db)
    n_targets = min(max_cavities, len(order))

    cavities = []
    remaining_volume = total_volume_budget_mm3

    for idx in order[:n_targets]:
        freq = surviving.target_freqs_hz[idx]

        # Skip frequencies below viable range
        if freq < 1500:
            continue

        max_vol = min(MAX_CAVITY_VOLUME_MM3, remaining_volume)
        if max_vol < 1.0:
            break

        cavity = design_cavity(freq, max_volume_mm3=max_vol)
        cavities.append(cavity)
        remaining_volume -= cavity.volume_mm3

    cavities.sort(key=lambda c: c.target_freq_hz)
    return cavities


def combined_response(
    cavities: list[HelmholtzCavity],
    freqs_hz: np.ndarray,
    vent: VentSpec | None = None,
) -> np.ndarray:
    """Compute the combined frequency response of a cavity array + vent.

    Each cavity contributes a Lorentzian response centered on its
    resonance frequency with width determined by Q factor.  If a vent
    is present, the low-frequency path shows 0 dB (natural pass-through)
    below cutoff — the vent doesn't add gain, it preserves what's there.

    Args:
        cavities: list of designed cavities.
        freqs_hz: frequency grid to evaluate on.
        vent: optional vent spec for open-fit low-frequency path.

    Returns:
        Combined gain in dB at each frequency.
    """
    cavity_response = np.zeros_like(freqs_hz)

    for cavity in cavities:
        f0 = cavity.actual_freq_hz
        Q = cavity.q_factor
        gain = cavity.gain_db

        if f0 <= 0 or Q <= 0:
            continue

        # Lorentzian response: G(f) = gain / (1 + Q²·((f/f0) - (f0/f))²)
        x = freqs_hz / f0
        cavity_response += gain / (1 + Q ** 2 * (x - 1.0 / x) ** 2)

    if vent is None:
        return cavity_response

    # Vent path: 0 dB below cutoff (natural), rolls off above
    vent_path = vent_transmission(vent, freqs_hz)

    # The ear hears whichever path is louder at each frequency.
    # Below cutoff: vent dominates (0 dB natural).
    # Above cutoff: cavities dominate (positive gain).
    # At crossover: smooth handoff — take the max of the two paths.
    return np.maximum(cavity_response, vent_path)


def vent_cutoff_frequency(
    vent_diameter_mm: float,
    vent_length_mm: float,
    residual_volume_mm3: float = 500.0,
) -> float:
    """Compute the acoustic cutoff frequency of an open vent.

    The vent + residual ear canal volume form a Helmholtz resonator.
    Below this frequency, sound passes through the vent with near-zero
    insertion loss.  Above it, the vent becomes acoustically opaque
    and the insert's cavities dominate.

    Args:
        vent_diameter_mm: vent bore diameter.
        vent_length_mm: vent length (insert thickness).
        residual_volume_mm3: air volume between insert tip and eardrum.
            Typical adult: 400-700 mm³.

    Returns:
        Cutoff frequency in Hz.
    """
    return helmholtz_frequency(residual_volume_mm3, vent_length_mm, vent_diameter_mm)


def vent_insertion_loss(
    vent_diameter_mm: float,
    vent_length_mm: float,
    freq_hz: float,
) -> float:
    """Estimate insertion loss through the vent at a given frequency.

    Below cutoff the vent is transparent (loss ~ 0 dB).  Above cutoff
    the loss rolls off at ~12 dB/octave (second-order high-pass on
    the transmitted sound).

    Returns:
        Insertion loss in dB (negative = attenuation).
    """
    f_cut = vent_cutoff_frequency(vent_diameter_mm, vent_length_mm)
    if f_cut <= 0 or freq_hz <= 0:
        return 0.0
    ratio = freq_hz / f_cut
    if ratio <= 1.0:
        return 0.0
    # Second-order rolloff above cutoff
    return float(-12.0 * np.log2(ratio))


def design_vent(
    cavity_floor_hz: float = 1500.0,
    insert_length_mm: float = 12.0,
    residual_volume_mm3: float = 500.0,
    min_diameter_mm: float = 0.8,
    max_diameter_mm: float = 3.0,
) -> VentSpec:
    """Design an open-fit vent with cutoff at the cavity floor.

    The vent diameter is chosen so that its acoustic cutoff matches
    the lowest frequency the passive cavities can reach.  Below this,
    natural sound passes through; above, cavities provide gain.

    Args:
        cavity_floor_hz: lowest frequency the cavities cover.
        insert_length_mm: insert thickness (= vent length).
        residual_volume_mm3: residual canal volume to eardrum.
        min_diameter_mm: minimum printable vent diameter.
        max_diameter_mm: maximum vent diameter (structural limit).

    Returns:
        VentSpec with optimized diameter.
    """
    # Solve: f_cut = (c/2π)√(A/(V·L_eff)) = cavity_floor_hz
    # A = π·r², L_eff = L + 1.7r
    # Iterate since L_eff depends on r
    best_d = min_diameter_mm
    best_error = float("inf")

    for d_mm in np.linspace(min_diameter_mm, max_diameter_mm, 200):
        f_cut = vent_cutoff_frequency(d_mm, insert_length_mm, residual_volume_mm3)
        error = abs(f_cut - cavity_floor_hz)
        if error < best_error:
            best_error = error
            best_d = d_mm

    actual_cutoff = vent_cutoff_frequency(best_d, insert_length_mm, residual_volume_mm3)
    loss_250 = vent_insertion_loss(best_d, insert_length_mm, 250.0)

    return VentSpec(
        diameter_mm=float(best_d),
        length_mm=insert_length_mm,
        cutoff_freq_hz=float(actual_cutoff),
        low_freq_loss_db=float(loss_250),
    )


def vent_transmission(
    vent: VentSpec,
    freqs_hz: np.ndarray,
    residual_volume_mm3: float = 500.0,
) -> np.ndarray:
    """Compute vent transmission gain across frequency.

    Returns 0 dB below cutoff (transparent), rolls off above.
    This is the natural-sound path — not amplification, just
    what gets through the vent.
    """
    f_cut = vent.cutoff_freq_hz
    if f_cut <= 0:
        return np.zeros_like(freqs_hz)

    transmission = np.zeros_like(freqs_hz)
    above = freqs_hz > f_cut
    transmission[above] = -12.0 * np.log2(freqs_hz[above] / f_cut)
    return transmission


def assemble_insert(
    cavities: list[HelmholtzCavity],
    canal_diameter_mm: float = 7.5,
    ear: str = "right",
    vent: VentSpec | None = None,
) -> InsertGeometry:
    """Assemble a complete insert geometry from cavities.

    Args:
        cavities: designed Helmholtz cavities.
        canal_diameter_mm: ear canal diameter.
        ear: "left" or "right".
        vent: open-fit vent spec (None = fully occluding).

    Returns:
        InsertGeometry with all dimensions.
    """
    total_cav_vol = sum(c.volume_mm3 for c in cavities)

    # Shell volume estimate: cylinder minus bore minus cavities minus vent
    r = canal_diameter_mm / 2
    length = 12.0
    bore_r = 1.0
    wall = MIN_WALL_THICKNESS_MM

    outer_vol = np.pi * r ** 2 * length
    bore_vol = np.pi * bore_r ** 2 * length
    vent_vol = 0.0
    if vent is not None:
        vent_r = vent.diameter_mm / 2
        vent_vol = np.pi * vent_r ** 2 * vent.length_mm

    shell_vol = outer_vol - bore_vol - total_cav_vol - vent_vol

    return InsertGeometry(
        ear=ear,
        canal_diameter_mm=canal_diameter_mm,
        insert_length_mm=length,
        wall_thickness_mm=wall,
        bore_diameter_mm=2.0,
        cavities=list(cavities),
        vent=vent,
        total_cavity_volume_mm3=total_cav_vol,
        shell_volume_mm3=max(0.0, shell_vol),
    )

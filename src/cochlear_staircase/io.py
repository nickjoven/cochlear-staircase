"""DPOAE data import and synthetic data generation."""

import csv
from pathlib import Path

import numpy as np

from .types import DPOAEMeasurement


# Standard DPOAE f2 frequencies used by most clinical equipment
STANDARD_F2_HZ = np.array([1000, 1500, 2000, 3000, 4000, 6000, 8000], dtype=np.float64)


def load_dpoae(path: str | Path, ear: str = "right", patient_id: str = "") -> DPOAEMeasurement:
    """Load DPOAE data from a CSV file.

    Auto-detects column layout.  Expects columns for frequency, DP amplitude,
    noise floor (optional), and SNR (optional).  Handles common clinical
    export formats.

    Args:
        path: path to CSV file.
        ear: "left" or "right".
        patient_id: optional patient identifier.

    Returns:
        DPOAEMeasurement with parsed data.
    """
    path = Path(path)
    rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        header_lower = [h.strip().lower() for h in header]

        # Auto-detect columns
        freq_col = _find_column(header_lower, ["f2", "freq", "frequency", "f2_hz", "f2 (hz)"])
        dp_col = _find_column(header_lower, ["dp", "dp_amplitude", "dpoae", "dp amplitude", "dp_db", "dp (db spl)"])
        noise_col = _find_column(header_lower, ["noise", "noise_floor", "nf", "noise floor", "nf (db spl)"])
        snr_col = _find_column(header_lower, ["snr", "snr_db", "snr (db)"])

        if freq_col is None or dp_col is None:
            raise ValueError(
                f"Cannot detect frequency and DP amplitude columns in {path}. "
                f"Header: {header}"
            )

        for row in reader:
            if not row or not row[0].strip():
                continue
            try:
                freq = float(row[freq_col])
                dp = float(row[dp_col])
                nf = float(row[noise_col]) if noise_col is not None else -30.0
                snr = float(row[snr_col]) if snr_col is not None else dp - nf
                rows.append((freq, dp, nf, snr))
            except (ValueError, IndexError):
                continue

    if not rows:
        raise ValueError(f"No valid DPOAE data rows found in {path}")

    data = np.array(rows)
    # Sort by frequency
    order = np.argsort(data[:, 0])
    data = data[order]

    return DPOAEMeasurement(
        f2_hz=data[:, 0],
        dp_amplitude_db=data[:, 1],
        noise_floor_db=data[:, 2],
        snr_db=data[:, 3],
        ear=ear,
        patient_id=patient_id,
    )


def _find_column(header: list[str], candidates: list[str]) -> int | None:
    """Find column index matching any candidate name."""
    for i, h in enumerate(header):
        for c in candidates:
            if c == h or c in h:
                return i
    return None


def generate_synthetic_dpoae(
    loss_type: str = "normal",
    seed: int = 42,
) -> DPOAEMeasurement:
    """Generate synthetic DPOAE data for testing.

    Args:
        loss_type: one of "normal", "mild_high_freq", "moderate_noise_induced",
                   "severe_sloping", "cookie_bite".
        seed: random seed.

    Returns:
        DPOAEMeasurement with realistic synthetic data.
    """
    rng = np.random.default_rng(seed)
    f2 = STANDARD_F2_HZ.copy()

    # Normal DPOAE: 10-20 dB SPL across frequencies
    normal = 15.0 + 5.0 * np.sin(np.linspace(0, np.pi, len(f2)))

    if loss_type == "normal":
        dp = normal + rng.normal(0, 1.5, len(f2))
    elif loss_type == "mild_high_freq":
        # Mild high-frequency loss: drops above 3 kHz
        loss = np.where(f2 > 3000, -0.008 * (f2 - 3000), 0)
        dp = normal + loss + rng.normal(0, 1.5, len(f2))
    elif loss_type == "moderate_noise_induced":
        # Noise-induced notch at 4 kHz
        notch = -20 * np.exp(-0.5 * ((np.log2(f2) - np.log2(4000)) / 0.3) ** 2)
        dp = normal + notch + rng.normal(0, 1.5, len(f2))
    elif loss_type == "severe_sloping":
        # Severe sloping loss: progressive drop
        loss = -25 * (np.log2(f2) - np.log2(1000)) / (np.log2(8000) - np.log2(1000))
        dp = normal + loss + rng.normal(0, 1.5, len(f2))
    elif loss_type == "cookie_bite":
        # Mid-frequency loss (cookie bite)
        mid_loss = -15 * np.exp(-0.5 * ((np.log2(f2) - np.log2(2000)) / 0.5) ** 2)
        dp = normal + mid_loss + rng.normal(0, 1.5, len(f2))
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    noise_floor = -25.0 + rng.normal(0, 2.0, len(f2))
    snr = dp - noise_floor

    return DPOAEMeasurement(
        f2_hz=f2,
        dp_amplitude_db=dp,
        noise_floor_db=noise_floor,
        snr_db=snr,
        ear="right",
        patient_id=f"synthetic_{loss_type}",
    )


def save_dpoae_csv(measurement: DPOAEMeasurement, path: str | Path) -> None:
    """Save DPOAE measurement to CSV."""
    path = Path(path)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["f2_hz", "dp_amplitude_db", "noise_floor_db", "snr_db"])
        for i in range(len(measurement.f2_hz)):
            writer.writerow([
                f"{measurement.f2_hz[i]:.1f}",
                f"{measurement.dp_amplitude_db[i]:.2f}",
                f"{measurement.noise_floor_db[i]:.2f}",
                f"{measurement.snr_db[i]:.2f}",
            ])

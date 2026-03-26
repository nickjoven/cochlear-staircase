"""Visualization: audiogram + tree overlay, K-K plots, frequency response."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .types import (
    DPOAEMeasurement,
    CochlearKKDecomposition,
    SternBrocotNode,
    SurvivingMediants,
    HelmholtzCavity,
    InsertGeometry,
)


def plot_dpoae(measurement: DPOAEMeasurement, ax: plt.Axes | None = None) -> plt.Figure:
    """Plot DPOAE measurement: amplitude, noise floor, and SNR."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    ax.plot(measurement.f2_hz, measurement.dp_amplitude_db,
            "o-", color="#2ecc71", linewidth=2, markersize=6, label="DP amplitude")
    ax.plot(measurement.f2_hz, measurement.noise_floor_db,
            "x--", color="#95a5a6", linewidth=1, markersize=5, label="Noise floor")
    ax.set_xscale("log")
    ax.set_xlabel("f2 (Hz)")
    ax.set_ylabel("Level (dB SPL)")
    ax.set_title(f"DPOAE — {measurement.ear} ear")
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig


def plot_kk_decomposition(
    decomp: CochlearKKDecomposition,
    ax_chi: plt.Axes | None = None,
    ax_compare: plt.Axes | None = None,
) -> plt.Figure:
    """Plot K-K decomposition: chi' and chi'' (predicted vs actual)."""
    if ax_chi is None or ax_compare is None:
        fig, (ax_chi, ax_compare) = plt.subplots(1, 2, figsize=(14, 5))
    else:
        fig = ax_chi.figure

    freqs = decomp.log_freqs

    ax_chi.plot(freqs, decomp.chi_prime, color="#3498db", linewidth=1)
    ax_chi.set_xscale("log")
    ax_chi.set_xlabel("Frequency (Hz)")
    ax_chi.set_ylabel("dB/bin")
    ax_chi.set_title("χ' (dispersive channel)")
    ax_chi.grid(True, alpha=0.3)

    n = min(len(decomp.chi_dp_actual), len(decomp.chi_double_prime))
    ax_compare.plot(freqs[:n], decomp.chi_dp_actual[:n],
                    color="#e74c3c", linewidth=1, alpha=0.7, label="Measured χ″")
    ax_compare.plot(freqs[:n], decomp.chi_double_prime[:n],
                    color="#2ecc71", linewidth=1, alpha=0.7, label="K-K predicted χ″")
    ax_compare.set_xscale("log")
    ax_compare.set_xlabel("Frequency (Hz)")
    ax_compare.set_ylabel("Normalized")
    ax_compare.set_title(f"χ″ measured vs predicted (r={decomp.correlation:.3f})")
    ax_compare.legend()
    ax_compare.grid(True, alpha=0.3)

    return fig


def plot_tree_overlay(
    measurement: DPOAEMeasurement,
    surviving: SurvivingMediants,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Audiogram with Stern-Brocot tree overlay showing alive/dead nodes."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    else:
        fig = ax.figure

    # DPOAE curve
    ax.plot(measurement.f2_hz, measurement.dp_amplitude_db,
            "k-", linewidth=2, alpha=0.5, label="DPOAE")

    # Alive nodes
    if surviving.nodes:
        alive_f = [n.freq_hz for n in surviving.nodes]
        alive_y = np.interp(
            np.log2(alive_f),
            np.log2(measurement.f2_hz),
            measurement.dp_amplitude_db,
        )
        sizes = [max(20, 80 - 10 * n.depth) for n in surviving.nodes]
        ax.scatter(alive_f, alive_y, s=sizes, c="#2ecc71", marker="o",
                   zorder=5, label=f"Alive ({len(surviving.nodes)})")

    # Dead nodes
    if surviving.dead_nodes:
        dead_f = [n.freq_hz for n in surviving.dead_nodes]
        dead_y = np.interp(
            np.log2(dead_f),
            np.log2(measurement.f2_hz),
            measurement.dp_amplitude_db,
        )
        sizes = [max(20, 80 - 10 * n.depth) for n in surviving.dead_nodes]
        ax.scatter(dead_f, dead_y, s=sizes, c="#e74c3c", marker="x",
                   zorder=5, label=f"Dead ({len(surviving.dead_nodes)})")

    # Threshold line
    ax.axhline(y=surviving.threshold_db - 25, color="gray", linestyle="--",
               alpha=0.4, label=f"SNR threshold ({surviving.threshold_db} dB)")

    ax.set_xscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Level (dB SPL)")
    ax.set_title("Stern-Brocot tree on DPOAE")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    return fig


def plot_frequency_response(
    cavities: list[HelmholtzCavity],
    surviving: SurvivingMediants | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure:
    """Plot combined frequency response of cavity array."""
    from .acoustics import combined_response

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))
    else:
        fig = ax.figure

    freqs = np.logspace(np.log10(500), np.log10(10000), 500)
    response = combined_response(cavities, freqs)

    ax.plot(freqs, response, "b-", linewidth=2, label="Combined response")

    # Mark individual cavities
    for cav in cavities:
        ax.axvline(x=cav.actual_freq_hz, color="#e67e22", alpha=0.3, linestyle="--")
        ax.annotate(
            f"{cav.actual_freq_hz:.0f} Hz\n{cav.gain_db:.1f} dB",
            xy=(cav.actual_freq_hz, cav.gain_db),
            fontsize=7, ha="center",
        )

    # Target gain overlay
    if surviving is not None and len(surviving.target_freqs_hz) > 0:
        ax.scatter(surviving.target_freqs_hz, surviving.target_gains_db,
                   c="#e74c3c", marker="v", s=50, zorder=5, label="Target gain")

    ax.set_xscale("log")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (dB)")
    ax.set_title("Insert frequency response")
    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig


def plot_full_analysis(
    measurement: DPOAEMeasurement,
    decomp: CochlearKKDecomposition,
    surviving: SurvivingMediants,
    cavities: list[HelmholtzCavity],
    save_path: str | None = None,
) -> plt.Figure:
    """Generate a full 4-panel analysis figure."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    plot_dpoae(measurement, ax=axes[0, 0])
    plot_kk_decomposition(decomp, ax_chi=axes[0, 1], ax_compare=axes[1, 0])
    plot_tree_overlay(measurement, surviving, ax=axes[1, 0])
    plot_frequency_response(cavities, surviving, ax=axes[1, 1])

    fig.suptitle(
        f"Cochlear Staircase Analysis — {measurement.ear} ear "
        f"(patient: {measurement.patient_id})",
        fontsize=13,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)

    return fig

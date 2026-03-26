"""Stern-Brocot tree generation and cochlear frequency mapping.

The Stern-Brocot tree enumerates all positive rationals in lowest terms.
Each node is the mediant (p1+p2)/(q1+q2) of its two parent fractions.
We map the tree onto the cochlear frequency axis to identify which
mediant frequencies have surviving hair cells (positive DPOAE) and which
are dead (absent or below-noise DPOAE).
"""

from fractions import Fraction

import numpy as np

from .types import (
    DPOAEMeasurement,
    CochlearKKDecomposition,
    SternBrocotNode,
    SurvivingMediants,
)


def build_tree(max_depth: int = 5, max_denominator: int = 50) -> list[SternBrocotNode]:
    """Generate the Stern-Brocot tree up to a given depth.

    Returns nodes sorted by fraction value (ascending).  Each node
    records its depth and parent fractions.

    Args:
        max_depth: maximum tree depth to generate.
        max_denominator: skip nodes with denominator > this.

    Returns:
        List of SternBrocotNode (without freq_hz set — use map_to_cochlea).
    """
    nodes = []
    # BFS: queue of (left_p, left_q, right_p, right_q, depth)
    queue = [(0, 1, 1, 0, 1)]  # 0/1 and 1/0 are the implicit boundaries

    while queue:
        lp, lq, rp, rq, depth = queue.pop(0)
        if depth > max_depth:
            continue

        mp = lp + rp
        mq = lq + rq

        if mq > max_denominator:
            continue

        nodes.append(SternBrocotNode(
            p=mp,
            q=mq,
            freq_hz=0.0,  # filled by map_to_cochlea
            depth=depth,
            parent_left=(lp, lq),
            parent_right=(rp, rq),
        ))

        queue.append((lp, lq, mp, mq, depth + 1))
        queue.append((mp, mq, rp, rq, depth + 1))

    nodes.sort(key=lambda n: n.p / n.q)
    return nodes


def map_to_cochlea(
    nodes: list[SternBrocotNode],
    f_min_hz: float = 500.0,
    f_max_hz: float = 10000.0,
) -> list[SternBrocotNode]:
    """Map Stern-Brocot fractions onto the cochlear frequency axis.

    The mapping is logarithmic: fraction value 0→f_min, 1→f_max in
    log-frequency space.  Fractions outside (0, 1) are clamped.

    Args:
        nodes: list of SternBrocotNode (freq_hz will be set).
        f_min_hz: lower cochlear frequency bound.
        f_max_hz: upper cochlear frequency bound.

    Returns:
        Same list with freq_hz populated.
    """
    log_min = np.log2(f_min_hz)
    log_max = np.log2(f_max_hz)
    log_range = log_max - log_min

    for node in nodes:
        frac = node.p / node.q
        frac = max(0.0, min(1.0, frac))
        log_f = log_min + frac * log_range
        node.freq_hz = 2.0 ** log_f

    return nodes


def identify_surviving(
    nodes: list[SternBrocotNode],
    measurement: DPOAEMeasurement,
    snr_threshold_db: float = 6.0,
) -> SurvivingMediants:
    """Classify tree nodes as alive or dead based on DPOAE SNR.

    At each node's frequency, interpolate the DPOAE SNR.  If SNR >
    threshold, the hair cell at that tonotopic position is functional.
    Dead nodes become targets for passive amplification.

    Args:
        nodes: Stern-Brocot nodes with freq_hz set.
        measurement: DPOAE measurement for interpolation.
        snr_threshold_db: minimum SNR for "alive" classification.

    Returns:
        SurvivingMediants with alive/dead classification and gain targets.
    """
    # Interpolate SNR at each node frequency
    log_f2 = np.log2(measurement.f2_hz)
    log_snr = measurement.snr_db

    alive = []
    dead = []

    for node in nodes:
        if node.freq_hz < measurement.f2_hz.min() or node.freq_hz > measurement.f2_hz.max():
            continue

        log_f = np.log2(node.freq_hz)
        snr_at_freq = float(np.interp(log_f, log_f2, log_snr))

        if snr_at_freq >= snr_threshold_db:
            alive.append(node)
        else:
            dead.append(node)

    # Target frequencies and gains for dead nodes
    if dead:
        target_freqs = np.array([n.freq_hz for n in dead])
        # Estimate gain deficit from DPOAE amplitude relative to normal
        # Normal DPOAE ~15 dB SPL; gain needed = max(0, 15 - measured)
        log_f2_meas = np.log2(measurement.f2_hz)
        dp_meas = measurement.dp_amplitude_db
        target_gains = np.array([
            max(0.0, 15.0 - float(np.interp(
                np.log2(n.freq_hz), log_f2_meas, dp_meas
            )))
            for n in dead
        ])
    else:
        target_freqs = np.array([])
        target_gains = np.array([])

    return SurvivingMediants(
        nodes=alive,
        dead_nodes=dead,
        target_freqs_hz=target_freqs,
        target_gains_db=target_gains,
        threshold_db=snr_threshold_db,
    )

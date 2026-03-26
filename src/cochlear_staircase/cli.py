"""CLI entry point with subcommands: analyze, design, export, pipeline."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def cmd_analyze(args):
    """Analyze DPOAE data: K-K decomposition and Stern-Brocot mapping."""
    from .io import load_dpoae
    from .kk import cochlear_kk_decomposition
    from .stern_brocot import build_tree, map_to_cochlea, identify_surviving
    from .stribeck import friction_factor, rank_ratio, collapse_confidence

    measurement = load_dpoae(args.csv, ear=args.ear)
    print(f"Loaded DPOAE: {len(measurement.f2_hz)} frequencies, "
          f"{measurement.f2_hz.min():.0f}–{measurement.f2_hz.max():.0f} Hz")

    decomp = cochlear_kk_decomposition(measurement)
    print(f"K-K correlation: r={decomp.correlation:.3f} (p={decomp.p_value:.4f})")

    # Stribeck diagnostics
    chi_p = decomp.chi_prime
    accumulated = float(np.sum(np.abs(chi_p)))
    a0 = float(np.median(np.cumsum(np.abs(chi_p))))
    ff = friction_factor(accumulated, a0)
    rr = rank_ratio(chi_p[-8:] if len(chi_p) >= 8 else chi_p)
    cc = collapse_confidence(chi_p[-8:] if len(chi_p) >= 8 else chi_p)
    print(f"Stribeck: ff={ff:.3f}, rank_ratio={rr:.2f}, collapse={cc:.3f}")

    # Stern-Brocot mapping
    nodes = build_tree(max_depth=4)
    nodes = map_to_cochlea(nodes)
    surviving = identify_surviving(nodes, measurement)
    print(f"Stern-Brocot: {len(surviving.nodes)} alive, "
          f"{len(surviving.dead_nodes)} dead")

    if len(surviving.target_freqs_hz) > 0:
        print("Target frequencies for amplification:")
        for f, g in zip(surviving.target_freqs_hz, surviving.target_gains_db):
            print(f"  {f:.0f} Hz: +{g:.1f} dB")

    if args.plot:
        from .viz import plot_full_analysis
        from .acoustics import design_cavity_array

        cavities = design_cavity_array(surviving)
        save_path = args.output if args.output else None
        if save_path is None and not args.no_save:
            save_path = str(Path(args.csv).stem) + "_analysis.png"

        plot_full_analysis(measurement, decomp, surviving, cavities, save_path)
        if save_path:
            print(f"Saved plot: {save_path}")

    return decomp, surviving


def cmd_design(args):
    """Design cavity array from DPOAE data."""
    from .io import load_dpoae
    from .kk import cochlear_kk_decomposition
    from .stern_brocot import build_tree, map_to_cochlea, identify_surviving
    from .acoustics import design_cavity_array, assemble_insert, helmholtz_frequency, design_vent

    measurement = load_dpoae(args.csv, ear=args.ear)
    decomp = cochlear_kk_decomposition(measurement)

    nodes = build_tree(max_depth=4)
    nodes = map_to_cochlea(nodes)
    surviving = identify_surviving(nodes, measurement)

    cavities = design_cavity_array(surviving)

    # Open-fit vent: let low frequencies pass naturally
    vent = design_vent(
        cavity_floor_hz=1500.0,
        insert_length_mm=12.0,
    )
    insert = assemble_insert(cavities, canal_diameter_mm=args.canal_diameter, ear=args.ear, vent=vent)

    print(f"Designed {len(cavities)} cavities:")
    for cav in cavities:
        f_check = helmholtz_frequency(cav.volume_mm3, cav.neck_length_mm, cav.neck_diameter_mm)
        print(f"  {cav.target_freq_hz:.0f} Hz → {cav.actual_freq_hz:.0f} Hz "
              f"(V={cav.volume_mm3:.1f} mm³, Q={cav.q_factor:.1f}, "
              f"gain={cav.gain_db:.1f} dB, verify={f_check:.0f} Hz)")

    print(f"\nVent: {vent.diameter_mm:.1f} mm dia, "
          f"cutoff={vent.cutoff_freq_hz:.0f} Hz, "
          f"250 Hz loss={vent.low_freq_loss_db:.1f} dB")
    print(f"\nInsert: {insert.canal_diameter_mm:.1f} mm dia, "
          f"{insert.insert_length_mm:.1f} mm long")
    print(f"  Total cavity volume: {insert.total_cavity_volume_mm3:.1f} mm³")
    print(f"  Shell volume: {insert.shell_volume_mm3:.1f} mm³")

    if args.output:
        design_data = {
            "ear": args.ear,
            "canal_diameter_mm": args.canal_diameter,
            "vent": {
                "diameter_mm": vent.diameter_mm,
                "length_mm": vent.length_mm,
                "cutoff_freq_hz": vent.cutoff_freq_hz,
                "low_freq_loss_db": vent.low_freq_loss_db,
            },
            "cavities": [
                {
                    "target_freq_hz": c.target_freq_hz,
                    "actual_freq_hz": c.actual_freq_hz,
                    "volume_mm3": c.volume_mm3,
                    "neck_length_mm": c.neck_length_mm,
                    "neck_diameter_mm": c.neck_diameter_mm,
                    "gain_db": c.gain_db,
                    "q_factor": c.q_factor,
                }
                for c in cavities
            ],
        }
        with open(args.output, "w") as f:
            json.dump(design_data, f, indent=2)
        print(f"Saved design: {args.output}")

    return insert


def cmd_export(args):
    """Export design JSON to STL."""
    try:
        from .cad import build_insert_solid, export_stl
    except ImportError:
        print("Error: CadQuery not installed. Install with: pip install cochlear-staircase[cad]")
        sys.exit(1)

    with open(args.design_json) as f:
        design = json.load(f)

    from .types import HelmholtzCavity, InsertGeometry

    cavities = [
        HelmholtzCavity(**c)
        for c in design["cavities"]
    ]
    insert = InsertGeometry(
        ear=design["ear"],
        canal_diameter_mm=design["canal_diameter_mm"],
        cavities=cavities,
        total_cavity_volume_mm3=sum(c.volume_mm3 for c in cavities),
    )

    solid = build_insert_solid(insert)
    export_stl(solid, args.output)
    print(f"Exported STL: {args.output}")


def cmd_pipeline(args):
    """Full pipeline: DPOAE CSV → STL."""
    from .io import load_dpoae
    from .kk import cochlear_kk_decomposition
    from .stern_brocot import build_tree, map_to_cochlea, identify_surviving
    from .acoustics import design_cavity_array, assemble_insert, combined_response, design_vent

    measurement = load_dpoae(args.csv, ear=args.ear)
    print(f"Loaded DPOAE: {len(measurement.f2_hz)} frequencies")

    decomp = cochlear_kk_decomposition(measurement)
    print(f"K-K correlation: r={decomp.correlation:.3f}")

    nodes = build_tree(max_depth=4)
    nodes = map_to_cochlea(nodes)
    surviving = identify_surviving(nodes, measurement)
    print(f"Surviving mediants: {len(surviving.nodes)} alive, "
          f"{len(surviving.dead_nodes)} dead")

    cavities = design_cavity_array(surviving)

    # Open-fit vent for sub-1500 Hz natural pass-through
    vent = design_vent(cavity_floor_hz=1500.0, insert_length_mm=12.0)
    print(f"Open-fit vent: {vent.diameter_mm:.1f} mm dia, "
          f"cutoff={vent.cutoff_freq_hz:.0f} Hz, "
          f"250 Hz loss={vent.low_freq_loss_db:.1f} dB")

    if not cavities:
        print("No cavities needed — hearing within normal range.")
        print("Vent-only insert provides natural low-frequency path.")

    insert = assemble_insert(cavities, canal_diameter_mm=7.5, ear=args.ear, vent=vent)
    print(f"Designed {len(cavities)} cavities, "
          f"total volume: {insert.total_cavity_volume_mm3:.1f} mm³")

    # Verify frequency response
    freqs = np.logspace(np.log10(500), np.log10(10000), 200)
    response = combined_response(cavities, freqs, vent=vent)
    peak_gain = float(np.max(response))
    print(f"Peak passive gain: {peak_gain:.1f} dB")

    # Export STL if CadQuery available
    output = args.output or "insert.stl"
    try:
        from .cad import build_insert_solid, export_stl
        solid = build_insert_solid(insert)
        export_stl(solid, output)
        print(f"Exported STL: {output}")
    except ImportError:
        print("CadQuery not available — skipping STL export.")
        print("Install with: pip install cochlear-staircase[cad]")

        # Save design JSON instead
        json_path = output.replace(".stl", ".json")
        design_data = {
            "ear": args.ear,
            "canal_diameter_mm": 7.5,
            "vent": {
                "diameter_mm": vent.diameter_mm,
                "length_mm": vent.length_mm,
                "cutoff_freq_hz": vent.cutoff_freq_hz,
                "low_freq_loss_db": vent.low_freq_loss_db,
            },
            "cavities": [
                {
                    "target_freq_hz": c.target_freq_hz,
                    "actual_freq_hz": c.actual_freq_hz,
                    "volume_mm3": c.volume_mm3,
                    "neck_length_mm": c.neck_length_mm,
                    "neck_diameter_mm": c.neck_diameter_mm,
                    "gain_db": c.gain_db,
                    "q_factor": c.q_factor,
                }
                for c in cavities
            ],
        }
        with open(json_path, "w") as f:
            json.dump(design_data, f, indent=2)
        print(f"Saved design JSON: {json_path}")


def main():
    parser = argparse.ArgumentParser(
        prog="cochlear-staircase",
        description="DPOAE-driven passive hearing aid insert design",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="Analyze DPOAE data")
    p_analyze.add_argument("csv", help="DPOAE CSV file")
    p_analyze.add_argument("--ear", default="right", choices=["left", "right"])
    p_analyze.add_argument("--plot", action="store_true", help="Generate plots")
    p_analyze.add_argument("--no-save", action="store_true", help="Don't save plots")
    p_analyze.add_argument("--output", "-o", help="Output file path")

    # design
    p_design = subparsers.add_parser("design", help="Design cavity array")
    p_design.add_argument("csv", help="DPOAE CSV file")
    p_design.add_argument("--ear", default="right", choices=["left", "right"])
    p_design.add_argument("--canal-diameter", type=float, default=7.5)
    p_design.add_argument("--output", "-o", help="Output design JSON")

    # export
    p_export = subparsers.add_parser("export", help="Export design to STL")
    p_export.add_argument("design_json", help="Design JSON file")
    p_export.add_argument("--output", "-o", default="insert.stl", help="Output STL")

    # pipeline
    p_pipeline = subparsers.add_parser("pipeline", help="Full pipeline: CSV → STL")
    p_pipeline.add_argument("csv", help="DPOAE CSV file")
    p_pipeline.add_argument("--ear", default="right", choices=["left", "right"])
    p_pipeline.add_argument("--output", "-o", help="Output STL file")

    args = parser.parse_args()

    if args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "design":
        cmd_design(args)
    elif args.command == "export":
        cmd_export(args)
    elif args.command == "pipeline":
        cmd_pipeline(args)


if __name__ == "__main__":
    main()

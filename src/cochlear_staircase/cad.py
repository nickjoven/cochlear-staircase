"""CadQuery geometry: cavity solid, shell, assembly, STL export.

Requires the [cad] extra: cadquery>=2.4, trimesh>=4.0
"""

from .types import HelmholtzCavity, InsertGeometry

try:
    import cadquery as cq
    HAS_CADQUERY = True
except ImportError:
    HAS_CADQUERY = False


def _require_cadquery():
    if not HAS_CADQUERY:
        raise ImportError(
            "CadQuery is required for STL generation. "
            "Install with: pip install cochlear-staircase[cad]"
        )


def build_shell(insert: InsertGeometry) -> "cq.Workplane":
    """Build the outer shell cylinder with sound bore."""
    _require_cadquery()

    r_outer = insert.canal_diameter_mm / 2
    r_bore = insert.bore_diameter_mm / 2
    length = insert.insert_length_mm

    shell = (
        cq.Workplane("XY")
        .cylinder(length, r_outer)
        .faces(">Z")
        .workplane()
        .hole(r_bore * 2, length)
    )
    return shell


def build_cavity_void(cavity: HelmholtzCavity, position_mm: tuple[float, float, float]) -> "cq.Workplane":
    """Build a single cavity void (sphere + neck cylinder).

    The cavity is modeled as a sphere (volume) connected to a cylinder (neck)
    that opens to the bore.
    """
    _require_cadquery()

    # Sphere radius from volume: V = (4/3)πr³
    import math
    r_sphere = (3 * cavity.volume_mm3 / (4 * math.pi)) ** (1 / 3)
    r_neck = cavity.neck_diameter_mm / 2

    x, y, z = position_mm

    # Cavity sphere
    sphere = (
        cq.Workplane("XY")
        .transformed(offset=(x, y, z))
        .sphere(r_sphere)
    )

    # Neck cylinder connecting sphere to bore
    neck = (
        cq.Workplane("XY")
        .transformed(offset=(x, y, z))
        .cylinder(cavity.neck_length_mm + r_sphere, r_neck)
    )

    return sphere.union(neck)


def build_insert_solid(insert: InsertGeometry) -> "cq.Workplane":
    """Build the complete insert: shell minus cavity voids."""
    _require_cadquery()
    import math

    solid = build_shell(insert)

    r_outer = insert.canal_diameter_mm / 2
    r_bore = insert.bore_diameter_mm / 2
    length = insert.insert_length_mm

    # Place cavities evenly around the bore, spaced along the length
    n_cavities = len(insert.cavities)
    if n_cavities == 0:
        return solid

    # Radial position: halfway between bore and outer wall
    r_place = (r_bore + r_outer) / 2

    for i, cavity in enumerate(insert.cavities):
        # Angular position (evenly spaced)
        angle = 2 * math.pi * i / n_cavities
        # Axial position (evenly spaced along length, with margins)
        z = -length / 2 + length * (i + 1) / (n_cavities + 1)

        x = r_place * math.cos(angle)
        y = r_place * math.sin(angle)

        void = build_cavity_void(cavity, (x, y, z))
        solid = solid.cut(void)

    return solid


def export_stl(solid: "cq.Workplane", path: str, tolerance: float = 0.01) -> None:
    """Export CadQuery solid to STL file."""
    _require_cadquery()
    cq.exporters.export(solid, path, exportType="STL", tolerance=tolerance)


def validate_stl(path: str) -> dict:
    """Validate STL file using trimesh."""
    try:
        import trimesh
    except ImportError:
        return {"valid": False, "error": "trimesh not installed"}

    mesh = trimesh.load(path)
    return {
        "valid": True,
        "is_watertight": mesh.is_watertight,
        "volume_mm3": float(mesh.volume),
        "n_faces": len(mesh.faces),
        "n_vertices": len(mesh.vertices),
    }

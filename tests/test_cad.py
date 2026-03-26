"""Tests for CAD module (skipped if CadQuery not installed)."""

import pytest

try:
    import cadquery
    HAS_CADQUERY = True
except ImportError:
    HAS_CADQUERY = False

from cochlear_staircase.acoustics import design_cavity, assemble_insert


@pytest.mark.skipif(not HAS_CADQUERY, reason="CadQuery not installed")
def test_build_shell():
    from cochlear_staircase.cad import build_shell
    from cochlear_staircase.types import InsertGeometry

    insert = InsertGeometry(ear="right", canal_diameter_mm=7.5)
    solid = build_shell(insert)
    assert solid is not None


@pytest.mark.skipif(not HAS_CADQUERY, reason="CadQuery not installed")
def test_build_insert_solid():
    from cochlear_staircase.cad import build_insert_solid

    cavity = design_cavity(3000.0)
    insert = assemble_insert([cavity])
    solid = build_insert_solid(insert)
    assert solid is not None


@pytest.mark.skipif(not HAS_CADQUERY, reason="CadQuery not installed")
def test_export_stl(tmp_path):
    from cochlear_staircase.cad import build_insert_solid, export_stl

    cavity = design_cavity(3000.0)
    insert = assemble_insert([cavity])
    solid = build_insert_solid(insert)

    stl_path = str(tmp_path / "test.stl")
    export_stl(solid, stl_path)

    import os
    assert os.path.exists(stl_path)
    assert os.path.getsize(stl_path) > 0

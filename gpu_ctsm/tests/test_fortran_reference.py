from pathlib import Path

from gpu_ctsm.reference import compare_fixture


def test_checked_out_fortran_leaf_reference():
    fixture = Path(__file__).resolve().parents[1] / "fixtures/leaf_reference.json"
    assert compare_fixture(fixture) == []

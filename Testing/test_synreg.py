"""NeuroPETLib.synreg re-exports PET4D's DICOMGatedDynamicPETLib.synreg (its own tests are in SlicerPET4D/Testing):
python -m pytest Testing. Skipped when PET4D cannot be found."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "NeuroPET"))
pytest.importorskip("scipy")
try:
    from NeuroPETLib import synreg as S  # noqa: E402
except ImportError as error:
    pytest.skip(f"PET4D not found: {error}", allow_module_level=True)


def test_reexports_pet4d_synreg():
    import DICOMGatedDynamicPETLib.synreg as pet4d
    assert S.synStage is pet4d.synStage and S.STEP_NAME == pet4d.STEP_NAME
    assert set(S.PRESETS) == {"Gentle", "Standard", "Strong"} and S.PIP_RELEASES == pet4d.PIP_RELEASES

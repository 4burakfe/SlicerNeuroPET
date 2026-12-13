"""SyN (ANTs) step of the iterative engine: moved to the PET4D extension (DICOMGatedDynamicPETLib.synreg, Burak
2026-12-10) so the Dynamic PET to CT/MR Registration offers it too. This module only re-exports it for older imports
(from NeuroPETLib import synreg); it needs PET4D importable (requireBaseExtension)."""

import importlib

from . import requireBaseExtension

requireBaseExtension()
_pet4d = importlib.import_module("DICOMGatedDynamicPETLib.synreg")
globals().update({key: value for key, value in vars(_pet4d).items() if not key.startswith("__")})

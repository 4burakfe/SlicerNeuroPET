"""FastSurfer regions in the Neuro workflows (NeuroPETLib.fastsurfer) and FastSurfer databases (normaldb): no Slicer
needed. The DeepNeuroSeg label table is used when a SlicerDeepNeuroSeg clone sits next to this one."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "NeuroPET"))
from NeuroPETLib import fastsurfer as fsr  # noqa: E402
from NeuroPETLib import normaldb  # noqa: E402
from NeuroPETLib import staticneuro as sn  # noqa: E402

ROWS = (
    (0, "Background", "Background", (0, 0, 0)),
    (8, "Left-Cerebellum-Cortex", "Cerebellum cortex L", (230, 148, 34)),
    (47, "Right-Cerebellum-Cortex", "Cerebellum cortex R", (230, 148, 34)),
    (7, "Left-Cerebellum-White-Matter", "Cerebellum white matter L", (220, 248, 164)),
    (46, "Right-Cerebellum-White-Matter", "Cerebellum white matter R", (220, 248, 164)),
    (12, "Left-Putamen", "Putamen L", (236, 13, 176)),
    (51, "Right-Putamen", "Putamen R", (236, 13, 176)),
    (16, "Brain-Stem", "Brain stem", (119, 159, 176)),
)


def test_region_method_of_headers():
    assert fsr.regionMethod({}) == fsr.ATLAS
    assert fsr.regionMethod(None) == fsr.ATLAS
    assert fsr.regionMethod({"regionMethod": "FastSurfer"}) == fsr.FASTSURFER
    assert fsr.isFastSurfer({"regionMethod": "fastsurfer"})
    assert fsr.methodFits(fsr.ATLAS, None) and fsr.methodFits(fsr.FASTSURFER, None)
    assert fsr.methodFits(fsr.ATLAS, {}) and not fsr.methodFits(fsr.FASTSURFER, {})
    assert fsr.methodFits(fsr.FASTSURFER, {"regionMethod": "fastsurfer"})
    assert not fsr.methodFits(fsr.ATLAS, {"regionMethod": "fastsurfer"})
    assert fsr.regionMethodTitle({"regionMethod": "fastsurfer"}) == "FastSurfer"
    assert fsr.fastSurferSettings({})["cortexGrowMm"] == fsr.DEFAULT_CORTEX_GROW_MM
    assert fsr.fastSurferSettings({"fastSurfer": {"cortexGrowMm": 0, "growInto": "outsideWm"}}) == {
        "cortexGrowMm": 0.0, "growInto": "outsideWm", "weights": ""}


def test_entries_and_references():
    entries = fsr.regionEntries(ROWS)
    assert [v for v, _, _ in entries] == [8, 47, 7, 46, 12, 51, 16]       # no background
    assert entries[0][2] == pytest.approx((230 / 255, 148 / 255, 34 / 255))
    assert [v for v, _, _ in fsr.regionEntries(ROWS, present=[0, 12, 51])] == [12, 51]
    assert fsr.regionValues(entries, "Putamen") == [12, 51]
    assert fsr.regionValues(entries, "putamen l") == [12]
    assert fsr.regionValues(entries, "Brain stem") == [16]
    assert fsr.regionValues(entries, "Cerebellum whole") == [7, 8, 46, 47]
    assert fsr.regionValues(fsr.regionEntries(ROWS, present=[8, 47]), "Cerebellum whole") == []   # a part missing
    names = fsr.referenceNames(entries)
    assert names[0] == fsr.DEFAULT_REFERENCE
    assert "Putamen" in names and "Cerebellum whole" in names and "Putamen L" not in names
    assert fsr.mergedName("Putamen R") == "Putamen" and fsr.mergedName("Brain stem") == "Brain stem"
    defaults = fsr.defaultReferenceNames()
    assert defaults[0] == fsr.DEFAULT_REFERENCE and "Cerebellum whole" in defaults and len(defaults) == 51
    assert fsr.referenceGroups() == [("Cerebellum whole", ["Cerebellum cortex", "Cerebellum white matter"])]


def test_structure_volumes():
    entries = fsr.regionEntries(ROWS)
    labels = np.zeros((10, 10, 10), dtype=np.int16)
    labels[:2, :, :] = 8            # 200 voxels
    labels[2:3, :, :] = 47          # 100
    labels[3:4, :5, :] = 12         # 50
    vox2ras = np.diag([2.0, 2.0, 2.0, 1.0])     # 8 uL voxels
    volumes = fsr.structureVolumes(labels, vox2ras, entries)
    assert volumes["Cerebellum cortex L"] == pytest.approx(1.6)
    assert volumes["Cerebellum cortex R"] == pytest.approx(0.8)
    assert volumes["Cerebellum cortex"] == pytest.approx(2.4)
    assert volumes["Putamen L"] == pytest.approx(0.4) and volumes["Putamen R"] == 0.0
    assert volumes["Putamen"] == pytest.approx(0.4)
    assert volumes["Cerebellum whole"] == pytest.approx(2.4)
    assert "Brain stem" in volumes and volumes["Brain stem"] == 0.0
    segments = fsr.segmentVolumes(volumes, "Cerebellum cortex", " (reference)")
    assert segments["Cerebellum cortex (reference)"] == pytest.approx(2.4)
    assert fsr.readVolumesJson(fsr.volumesJson(volumes))["Putamen L"] == pytest.approx(0.4)
    assert fsr.readVolumesJson("not json") == {}
    text = fsr.volumesCsv(volumes, entries)
    lines = text.splitlines()
    assert lines[0] == "Region,Volume (mL)"
    assert lines[1] == '"Cerebellum cortex L",1.6000'
    assert any(line.startswith('"Cerebellum whole",') for line in lines)


def test_fastsurfer_header(tmp_path):
    header = normaldb.newHeader("FS UCB-J", normaldb.DYNAMIC, regionMethod=fsr.FASTSURFER, nuclide="C-11",
                                tracer="UCB-J", referenceStructure="Cerebellum cortex",
                                fastSurfer={"cortexGrowMm": 1.5, "growInto": "outside"})
    assert header["regionMethod"] == fsr.FASTSURFER
    assert header["regionAtlas"] == fsr.REGION_ATLAS
    assert header["fastSurfer"]["cortexGrowMm"] == 1.5
    assert not normaldb.isSpecified(header["normalization"])
    assert normaldb.validateHeader(header) == []
    bad = dict(header, referenceRegion=normaldb.REF_CUSTOM)
    assert any("FastSurfer" in e for e in normaldb.validateHeader(bad))
    assert any("region method" in e for e in normaldb.validateHeader(dict(header, regionMethod="other")))
    folder = normaldb.createDatabase(str(tmp_path), header)
    summary = normaldb.summary(folder, normaldb.readHeader(folder))
    assert summary["regionMethod"] == "FastSurfer"
    assert summary["segmentation"] == fsr.REGIONS_TITLE
    assert summary["registration"] == "None (own T1)"
    assert normaldb.matchesFilters(summary, {"regionMethod": "FastSurfer"})
    assert not normaldb.matchesFilters(summary, {"regionMethod": "Atlas"})
    assert "regionMethod" in dict(normaldb.FILTER_KEYS)
    # an atlas database (and an old header without the key) stays atlas
    atlas = normaldb.newHeader("FDG", nuclide="F-18", tracer="FDG")
    assert atlas["regionMethod"] == fsr.ATLAS and atlas["regionAtlas"] == normaldb.DEFAULT_REGION_ATLAS
    old = dict(atlas)
    old.pop("regionMethod")
    assert fsr.regionMethod(old) == fsr.ATLAS
    # the Regions step's settings of the database
    settings = sn.regionSettings(folder, header)
    assert settings["regionMethod"] == fsr.FASTSURFER and settings["cortexGrowMm"] == 1.5
    assert settings["referenceAtlasRegion"] == "Cerebellum cortex"
    lines = sn.settingsText(settings)
    assert lines[0] == f"Regions: {fsr.REGIONS_TITLE}" and lines[1].startswith("Grow cortex: 1.5 mm")
    assert normaldb.volumesFileName("sub-01") == "subjects/sub-01/sub-01_volumes.csv"
    assert normaldb.fastSurferRegionsFileName("sub-01") == "subjects/sub-01/regions_fastsurfer.seg.nrrd"
    assert "volumesFile" in normaldb.SUBJECT_COLUMNS
    json.dumps(header)


def _deepNeuroSegLabels():
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "SlicerDeepNeuroSeg", "DeepNeuroSeg")
    if not os.path.isdir(os.path.join(folder, "DeepNeuroSegLib")):
        pytest.skip("no SlicerDeepNeuroSeg clone next to this one")
    sys.path.insert(0, folder)
    from DeepNeuroSegLib.fastsurfer import labels
    return labels


def test_region_values_csv():
    text = fsr.regionValuesCsv({"Putamen L": 8.123456789, "Caudate L": 6.0}, {"Putamen L": 2.5, "Caudate L": 1.9},
                               {"Putamen L": 4.25}, order=["Putamen L", "Caudate L"])
    lines = text.strip().split("\n")
    assert lines[0] == "Region,SUVmean,SUVR,Volume (mL)"
    assert lines[1] == '"Putamen L",8.12346,2.5,4.25'
    assert lines[2] == '"Caudate L",6,1.9,'
    assert fsr.regionValuesCsv({"A": 1.0}).strip().split("\n")[0] == "Region,SUVmean"
    assert normaldb.regionValuesFileName("sub-01").endswith("sub-01_regional_values.csv")
    assert "regionValuesFile" in normaldb.SUBJECT_COLUMNS and "volumesFile" in normaldb.SUBJECT_COLUMNS


def test_structures_match_deepneuroseg():
    labels = _deepNeuroSegLabels()
    entries = fsr.regionEntries(labels.LABELS)
    assert len(entries) == len(labels.LABELS) - 1
    merged = []
    for _, name, _ in entries:
        if fsr.mergedName(name) not in merged:
            merged.append(fsr.mergedName(name))
    assert tuple(merged) == fsr.STRUCTURES
    assert fsr.regionValues(entries, fsr.DEFAULT_REFERENCE) == [8, 47]
    assert fsr.regionValues(entries, "Cerebellum whole") == [7, 8, 46, 47]
    pytest.importorskip("scipy")
    from DeepNeuroSegLib.fastsurfer import pipeline
    assert [key for key, _ in fsr.GROW_INTO] == [pipeline.GROW_OUTSIDE, pipeline.GROW_OUTSIDE_WM]
    assert fsr.DEFAULT_GROW_INTO == pipeline.GROW_OUTSIDE


def test_registration_brain_mask_dilation():
    pytest.importorskip("scipy")
    mask = np.zeros((20, 20, 20), dtype=bool)
    mask[10, 10, 10] = True
    ijkToRas = np.diag([2.0, 1.0, 1.0, 1.0])            # i 2 mm, j and k 1 mm
    grown = fsr.dilatedMask(mask, ijkToRas, 2.0)
    assert grown.dtype == np.uint8
    # along i (the array's last axis) 2 mm is one voxel, along k (first axis) two voxels
    assert grown[10, 10, 11] == 1 and grown[10, 10, 12] == 0
    assert grown[12, 10, 10] == 1 and grown[13, 10, 10] == 0
    assert grown[10, 12, 10] == 1
    assert np.array_equal(fsr.dilatedMask(mask, ijkToRas, 0), mask.astype(np.uint8))
    assert not fsr.dilatedMask(np.zeros((4, 4, 4), bool), ijkToRas, 3).any()


def test_closed_brain_for_the_3d_views():
    """The Review 3D views' brain (display only): the whole FastSurfer brain with a 2-voxel sulcus between two cortex
    slabs closed by DEFAULT_SURFACE_CLOSING_MM, the outer surface not grown, the CSF label left out; the cortex itself
    not grown by default."""
    assert fsr.DEFAULT_CORTEX_GROW_MM == 0.0
    assert fsr.DEFAULT_SURFACE_CLOSING_MM == 0.0 and fsr.DEFAULT_SSP_FWHM_MM == 2.0
    labels = np.zeros((24, 24, 24), dtype=np.int16)
    labels[5:19, 5:19, 5:9] = 1035
    labels[5:19, 5:19, 11:15] = 1035          # i 9, 10: the sulcus (2 mm)
    labels[10, 10, 20] = fsr.CSF_LABEL
    closed = fsr.closedBrain(labels, np.eye(4), 3.0)
    assert closed[10, 10, 9] and closed[10, 10, 10]                   # the sulcus closed
    assert closed[labels == 1035].all()
    assert not closed[10, 10, 15] and not closed[10, 10, 4]           # not grown outward
    assert not closed[10, 10, 20] and not closed[0, 0, 0]
    open_ = fsr.closedBrain(labels, np.eye(4), 0.0)
    assert not open_[10, 10, 9]
    smoothed = normaldb.smoothMap((labels > 0).astype(np.float32), fsr.DEFAULT_SSP_FWHM_MM, (1.0, 1.0, 1.0))
    assert 0 < smoothed[10, 10, 9] < 1 and smoothed[0, 0, 0] < 1e-6


def _blobs(centers, spacing=2.0, shape=(90, 110, 90), radius=5.0):
    """(labels (k, j, i), ijkToRas) with a ball of each label at its RAS centre."""
    m = np.diag([spacing, spacing, spacing, 1.0])
    m[:3, 3] = -np.array(shape[::-1], dtype=float) * spacing / 2.0 + np.array([0.0, -18.0, 10.0])
    labels = np.zeros(shape, np.int16)
    k, j, i = np.indices(shape)
    ras = np.stack([i, j, k], axis=-1) * spacing + m[:3, 3]
    for label, center in centers.items():
        labels[np.linalg.norm(ras - center, axis=-1) <= radius] = label
    return labels, m


def test_head_orientation_from_regions():
    from NeuroPETLib import peel, ssp
    keys = [k for k, v in fsr.MNI_CENTROIDS.items() if k not in fsr.ORIENTATION_LEFT_OUT and v[3] >= 2.0]
    standard = {k: np.array(fsr.MNI_CENTROIDS[k][:3]) for k in keys}
    labels, m = _blobs(standard)
    found = fsr.standardOrientation(labels, m)
    assert found is not None and found["degrees"] < 1.0
    # the head pitched 15 degrees (nose down), rolled 5 and moved: the turn back found within a degree
    pitch, roll = np.radians(15.0), np.radians(5.0)
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    ry = np.array([[np.cos(roll), 0, np.sin(roll)], [0, 1, 0], [-np.sin(roll), 0, np.cos(roll)]])
    turn = ry @ rx
    shift = np.array([4.0, -6.0, 8.0])
    labels, m = _blobs({k: turn @ c + shift for k, c in standard.items()})
    found = fsr.standardOrientation(labels, m)
    assert found is not None
    error = found["rotation"] @ turn
    assert np.degrees(np.arccos(np.clip((np.trace(error) - 1) / 2, -1, 1))) < 1.0
    assert abs(found["degrees"] - np.degrees(np.arccos((np.trace(turn) - 1) / 2))) < 1.0
    assert "pitch" in fsr.orientationNote(found)
    # the views follow the head: the camera above the standard head is above the turned one
    direction, up = ssp.camera("Top", found["rotation"])
    assert np.allclose(direction, turn @ np.array([0.0, 0.0, 1.0]), atol=0.02)
    assert np.allclose(up, turn @ np.array([0.0, 1.0, 0.0]), atol=0.02)
    d, u = ssp.cutCamera((1.0, 1.0, 1.0), found["rotation"])
    d0, u0 = ssp.cutCamera((1.0, 1.0, 1.0))
    assert np.allclose(d, turn @ d0, atol=0.02) and np.allclose(u, turn @ u0, atol=0.02)
    # the unfolded map's rays turned the same way
    depth = peel.depthMap(peel.brainMask(labels > 0, m), m)
    plain = peel.unfoldRays(depth, m, "Scroll")
    turned = peel.unfoldRays(depth, m, "Scroll", rotation=found["rotation"])
    assert np.allclose(turned.directions, plain.directions @ turn.T, atol=0.02)
    # too few regions: no turn
    assert fsr.standardOrientation(labels * (labels < 20), m) is None

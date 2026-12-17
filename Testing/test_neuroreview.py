"""Tests of the Static Neuro Review helpers without Slicer: python -m pytest Testing."""
import math
import os
import sys
import xml.dom.minidom

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "NeuroPET"))
from NeuroPETLib import neuroreview as nr, normaldb  # noqa: E402


def test_score_mask_and_sd_floor():
    mean = np.array([0.0, 0.4, 5.0, 10.0, np.nan], dtype=np.float32)
    assert nr.scoreMask(mean).tolist() == [False, False, True, True, False]     # above 5 % of the maximum
    brain = np.array([1, 1, 0, 1, 1])
    assert nr.scoreMask(mean, brain).tolist() == [False, False, False, True, False]
    # without the 5 % mean mask: the brain mask alone (finite mean); without a brain mask, the mean above 0
    assert nr.scoreMask(mean, brain, None).tolist() == [True, True, False, True, False]
    assert nr.scoreMask(mean, None, None).tolist() == [False, True, True, True, False]
    with pytest.raises(ValueError):
        nr.scoreMask(mean, np.ones(3))
    sd = np.array([0.0, 1.0, 1.0, 0.01, 2.0], dtype=np.float32)
    floored = nr.sdFloor(sd, np.array([0, 1, 1, 1, 1], bool), 0.5)
    assert floored.tolist() == pytest.approx([0.5, 1.0, 1.0, 0.5, 2.0])


def test_uptake_mask():
    mean = np.array([[0.0, 2.0, 4.0, 6.0, 8.0, 10.0]], dtype=np.float32)
    scored = nr.scoreMask(mean, fraction=0.3)       # above 30 % of 10
    assert scored.tolist() == [[False, False, True, True, True, True]]
    shown = nr.uptakeMask(mean, scored)             # above 50 %: the white matter (low in the normals) hidden
    assert shown.tolist() == [[False, False, False, True, True, True]]
    assert nr.uptakeMask(mean, scored, 0.75).tolist() == [[False, False, False, False, True, True]]
    assert not nr.uptakeMask(mean, np.zeros_like(scored), 0.3).any()


def test_grey_matter_mask_and_hidden_scores():
    gm = np.array([0.0, 0.3, 0.5, 0.9, np.nan], dtype=np.float32)
    scored = np.array([1, 1, 1, 0, 1], bool)
    assert nr.greyMatterMask(gm, scored).tolist() == [False, False, True, False, False]
    assert nr.greyMatterMask(gm, scored, 0.25).tolist() == [False, True, True, False, False]
    scores = np.array([-3.0, -1.0, 0.5, 2.5, 4.0], dtype=np.float32)
    mask = np.array([1, 1, 1, 1, 0], bool)
    shown = nr.maskedScores(scores, mask, hideBelow=2.0)
    assert shown.tolist() == [-3.0, nr.OUTSIDE, nr.OUTSIDE, 2.5, nr.OUTSIDE]
    assert nr.maskedScores(scores, mask).tolist()[:4] == [-3.0, -1.0, 0.5, 2.5]
    halved = nr.maskedScores(scores, mask, factor=2.0, hideBelow=1.0)     # hidden after the factor (t)
    assert halved.tolist()[:4] == [-1.5, nr.OUTSIDE, nr.OUTSIDE, 1.25]


def test_brightness_colors():
    values = np.array([0.0, 1.0, 2.0, 4.0, -1.0], dtype=np.float32)
    brightness = nr.petBrightness(values, percentile=100.0, gamma=1.0)
    assert brightness.tolist() == pytest.approx([0.0, 0.25, 0.5, 1.0, 0.0])
    rgba = np.array([[0, 0, 1, 1], [0, 1, 0, 1], [1, 0, 0, 1]], dtype=float)       # blue, green, red
    scores = np.array([-5.0, 0.0, 9.0, 5.0, 0.0], dtype=np.float32)
    rgb = nr.brightnessColors(scores, brightness, rgba, 5.0)
    assert rgb.dtype == np.uint8 and rgb.shape == (5, 3)
    assert rgb[0].tolist() == [0, 0, 0]                     # no uptake: black whatever the score
    assert rgb[1].tolist() == [0, 64, 0]                    # 0: green, a quarter bright
    assert rgb[2].tolist() == [128, 0, 0]                   # above the window: red
    assert rgb[3].tolist() == [255, 0, 0]
    # a window of -5 .. 0 (below the normals only): 0 at its top end
    low = nr.brightnessColors(np.array([-5.0, 0.0, 3.0]), np.ones(3), rgba, 0.0, -5.0)
    assert low[0].tolist() == [0, 0, 255] and low[1].tolist() == [255, 0, 0] and low[2].tolist() == [255, 0, 0]


def test_voxel_scores_sign_and_t():
    mean = np.full(4, 10.0, np.float32)
    sd = np.full(4, 2.0, np.float32)
    patient = np.array([6.0, 10.0, 14.0, 6.0], np.float32)
    mask = np.array([1, 1, 1, 0], bool)
    z = nr.scoreMap(patient, mean, sd, mask, nr.SCORE_Z)
    assert z.tolist() == pytest.approx([-2.0, 0.0, 2.0, 0.0])        # below the mean: negative
    t = nr.scoreMap(patient, mean, sd, mask, nr.SCORE_T, n=4)
    assert t[0] == pytest.approx(-2.0 / math.sqrt(1.25))
    with pytest.raises(ValueError):
        nr.scoreMap(patient[:3], mean, sd, mask)
    assert nr.regionScore(6, 10, 2, kind=nr.SCORE_Z) == pytest.approx(-2.0)
    assert nr.regionScore(6, 10, 2, 4, nr.SCORE_T) == pytest.approx(-2.0 / math.sqrt(1.25))
    assert nr.regionScore(6, 10, 0) is None and nr.regionScore(None, 10, 1) is None


def test_patient_group():
    header = {"ageStratified": True, "ageGroups": [{"name": "Young", "min": 20, "max": 49},
                                                   {"name": "Old", "min": 50, "max": 90}],
              "statistics": {"groups": {"master": {"name": "Master", "mean": "a", "sd": "b", "n": 10},
                                        "age_Young": {"name": "Young", "mean": "c", "sd": "d", "n": 4}}}}
    assert nr.statisticsGroups(header)[0][0] == normaldb.MASTER
    key = normaldb.groupKey("Young")
    assert nr.patientGroup(header, 30)[0] == key
    assert nr.patientGroup(header, None)[0] == normaldb.MASTER
    assert nr.patientGroup(header, 60)[0] == normaldb.MASTER       # Old has no maps
    assert nr.patientGroup({"statistics": header["statistics"]}, 30)[0] == normaldb.MASTER


def test_regions():
    values = np.arange(8, dtype=np.float32)
    masks = {"A": values < 4, "B": values >= 4, "Empty": values > 100}
    means = nr.regionMeans(values, masks)
    assert means["A"] == pytest.approx(1.5) and means["B"] == pytest.approx(5.5) and math.isnan(means["Empty"])
    subjects = {"s1": {"A": 1.0, "B": 2.0}, "s2": {"A": 3.0, "B": 4.0}, "s3": {"A": 5.0}}
    groups = {"master": {"name": "Master", "ids": ["s1", "s2", "s3"]}, "g": {"name": "G", "ids": ["s1"]}}
    stats = nr.regionStatistics(subjects, groups)
    assert set(stats) == {"master"}
    assert stats["master"]["regions"]["A"] == pytest.approx([3.0, 2.0, 3])
    assert stats["master"]["regions"]["B"][2] == 2
    found, missing = nr.matchRegions(stats, "master", ["a ", "C"])
    assert list(found) == ["a "] and missing == ["C"]
    approx = nr.approximateRegions(values, np.ones(8), {"A": masks["A"]})
    assert approx["A"] == pytest.approx([1.5, 1.0, None])
    assert nr.masksSignature(masks) == nr.masksSignature(dict(reversed(list(masks.items()))))
    assert nr.masksSignature(masks) != nr.masksSignature(masks, extra=(2,))
    rows = nr.tableRows({"A": 6.0, "X": 1.0}, {"A": 7.0}, {"A": [10.0, 2.0, 4]}, nr.SCORE_Z)
    assert rows[0] == ("A", 7.0, 6.0, 10.0, 2.0, 4, pytest.approx(-2.0))
    assert rows[1][-1] is None
    assert nr.isDroppedSegment("Optic Chiasm") and not nr.isDroppedSegment("Putamen R")


def test_label_map_and_lookup():
    a = np.zeros((2, 3, 4), dtype=bool)
    b = np.zeros((2, 3, 4), dtype=bool)
    a[0, 0, :2] = True
    b[0, 0, 1:3] = True                             # overlaps A at i = 1: A kept
    labels, names = nr.labelMap({"A": a, "B": b}, a.shape)
    assert names == ["A", "B"] and labels[0, 0].tolist() == [1, 1, 2, 0]
    ijkToRas = np.diag([2.0, 1.0, 1.0, 1.0])      # x = 2 i
    assert nr.labelAt(labels, ijkToRas, (4.0, 0.0, 0.0)) == 2
    assert nr.labelAt(labels, ijkToRas, (0.9, 0.2, 0.0)) == 1
    assert nr.labelAt(labels, ijkToRas, (100.0, 0.0, 0.0)) == 0


def test_inside_point():
    labels = np.zeros((1, 9, 9), dtype=np.int16)
    labels[0, 0, :] = 1                             # an L: its centroid is outside it
    labels[0, :, 0] = 1
    point = nr.insidePoint(labels, 1)
    assert labels[point] == 1
    assert nr.insidePoint(labels, 2) is None


def test_json_roundtrip(tmp_path):
    path = os.path.join(tmp_path, "stats", "regions.json")
    nr.writeJson(path, nr.regionsDocument({"master": {}}, "suvrFile", 3))
    assert nr.readJson(path)["version"] == 3
    assert nr.readJson(os.path.join(tmp_path, "none.json")) is None
    header = {"statistics": {"regions": nr.REGIONS_FILE}}
    assert nr.regionsPath(str(tmp_path), header) == path
    assert nr.regionsPath(str(tmp_path), {}) is None


def test_score_colors():
    ramp = np.linspace(0, 1, 256)[:, None] * np.ones((1, 3))
    rgba = nr.divergingColors(ramp, count=5)               # window -m, -m/2, 0, m/2, m
    assert rgba[:, 3].tolist() == [1, 1, 1, 1, 1]
    assert rgba[0, :3].tolist() == [0, 0, 0] and rgba[4, :3].tolist() == [1, 1, 1]
    hypo = nr.divergingColors(ramp, hypoOnly=True, count=5)
    assert hypo[3, :3].tolist() == list(nr.GREY) and hypo[4, :3].tolist() == list(nr.GREY)
    assert hypo[2, :3].tolist() == pytest.approx([0.5, 0.5, 0.5], abs=0.01)    # 0 keeps its colour
    same, window = nr.scoreColors(ramp, nr.SIDE_ALL, 4.0, count=5)
    assert window == (-4.0, 4.0) and np.allclose(same, rgba)
    below, window = nr.scoreColors(ramp, nr.SIDE_BELOW, 4.0, count=5)     # -4, -3, -2, -1, 0
    assert window == (-4.0, 0.0)
    assert below[0, :3].tolist() == [1, 1, 1] and below[3, :3].tolist() == pytest.approx([0.25] * 3, abs=0.01)
    assert below[4, :3].tolist() == list(nr.GREY)        # 0 (and above, clamped) grey
    low, _ = nr.scoreColors(ramp, nr.SIDE_THRESHOLD, 4.0, -2.0, count=5)
    assert low[1, :3].tolist() == pytest.approx([0.75] * 3, abs=0.01) and low[2, :3].tolist() == pytest.approx(
        [0.5] * 3, abs=0.01)                               # -2 itself colored
    assert low[3, :3].tolist() == list(nr.GREY) and low[4, :3].tolist() == list(nr.GREY)
    ramp5 = np.linspace(0, 1, 5)[:, None] * np.ones((1, 3))
    kept, window = nr.scoreColors(ramp5, nr.SIDE_THRESHOLD, 4.0, -2.0, count=5, neutralMidpoint=True)
    assert window == (-4.0, 4.0) and kept[0, :3].tolist() == [0, 0, 0] and kept[1, :3].tolist() == [0.25] * 3
    assert all(kept[i, :3].tolist() == list(nr.GREY) for i in (2, 3, 4))
    masked = nr.maskedScores(np.array([2.0, -4.0]), np.array([True, False]), 2.0)
    assert masked.tolist() == [1.0, nr.OUTSIDE]


def test_score_color_tables():
    for label in ("Plasma", "Viridis"):
        table = nr.colorTable(label)
        assert table.shape == (256, 3) and table.min() >= 0 and table.max() <= 1
    assert np.allclose(nr.colorTable("Viridis")[-1], (0xfd / 255, 0xe7 / 255, 0x25 / 255))
    assert nr.colorTable("ColdToHotRainbow") is None
    assert {"Plasma", "Viridis"} <= set(nr.SCORE_COLORMAPS)
    assert nr.SCORE_COLORMAPS[:2] == ("SSP_Turbo", "SSP_IceFire") and nr.DEFAULT_MAXIMUM == 7.0
    for label in [label for label in nr.SCORE_COLORMAPS if label.startswith("SSP")]:
        table = nr.colorTable(label)
        assert table.shape == (256, 3) and table.min() >= 0 and table.max() <= 1, label
    rainbow = nr.colorTable("SSP_Rainbow")
    assert rainbow[0].tolist() == [0, 0, 0] and rainbow[-1].tolist() == [1, 1, 1]
    assert rainbow[126].tolist() == pytest.approx([0, 1, 0])
    steps = nr.colorTable("SSP_Rainbow10")
    assert len({tuple(row) for row in steps}) == 10 and steps[25].tolist() == [0, 0, 0]
    assert steps[26].tolist() == [0.3, 0, 0.5] and steps[-1].tolist() == [1, 1, 1]
    assert nr.colorTable("SSP-PET-DICOM")[63].tolist() == pytest.approx([0, 0, 0.8])
    ice = nr.colorTable("SSP_IceFire")
    assert ice[0].tolist() == [0, 1, 1] and ice[127].tolist() == [0, 0, 0]          # cyan, black at 0
    assert ice[-1].tolist() == pytest.approx([1, 1, 0.752941])
    fire = nr.colorTable("SSP_IceFire2")
    assert fire[0].tolist() == [1, 1, 1] and fire[128].tolist() == pytest.approx([0.25098] * 3)
    assert fire[-1].tolist() == [1, 1, 0] and "SSP_IceFire2" in nr.SCORE_COLORMAPS
    assert set(nr.NEUTRAL_MIDPOINT_COLORMAPS) <= set(nr.SCORE_COLORMAPS)


def test_reference_regions_left_out():
    assert nr.isReferenceRegion("Cerebellum Gray Matter (reference)")
    assert nr.isReferenceRegion("My mask (Reference)", "custom")
    assert nr.isReferenceRegion("Cerebellum Gray Matter", "atlasRegion", "Cerebellum Gray Matter")
    assert nr.isReferenceRegion("Cerebellum Gray Matter L", "atlasRegion", "Cerebellum Gray Matter")
    assert not nr.isReferenceRegion("Cerebellum White Matter", "atlasRegion", "Cerebellum Gray Matter")
    assert not nr.isReferenceRegion("Putamen R", "atlasRegion", "Pons")
    assert not nr.isReferenceRegion("Precuneus", "global") and not nr.isReferenceRegion("Precuneus")


def test_layout_xml():
    document = xml.dom.minidom.parseString(nr.layoutXml())
    tags = [v.getAttribute("singletontag") for v in document.getElementsByTagName("view")]
    assert len(tags) == 15 and nr.TABLE_VIEW in tags
    assert nr.sliceViewName(nr.SCORE_ROW, "Sagittal") in tags and nr.sspViewName("Right") in tags
    assert nr.sspViewName("LeftMedial") in tags and nr.sspViewName("RightMedial") in tags
    dual = xml.dom.minidom.parseString(nr.layoutXml(nr.LAYOUT_DUAL, ' name="main"'))
    layouts = dual.documentElement.getElementsByTagName("layout")
    assert dual.documentElement.tagName == "viewports"
    assert layouts[0].getAttribute("name") == "main"
    floating = [l for l in layouts if l.getAttribute("dockable") == "true"]
    assert len(floating) == 1 and len(floating[0].getElementsByTagName("view")) == 8
    assert len(xml.dom.minidom.parseString(nr.layoutXml(nr.LAYOUT_SLICES)).getElementsByTagName("view")) == 7
    sspTags = [v.getAttribute("singletontag")
               for v in xml.dom.minidom.parseString(nr.layoutXml(nr.LAYOUT_SSP)).getElementsByTagName("view")]
    assert len(sspTags) == 9 and nr.TABLE_VIEW in sspTags
    low = xml.dom.minidom.parseString(nr.layoutXml(nr.LAYOUT_SSP_LOW))
    lowTags = [v.getAttribute("singletontag") for v in low.getElementsByTagName("view")]
    assert len(lowTags) == 17 and nr.sspViewName("RightMedial", nr.SSP_LOW) in lowTags
    assert set(lowTags) | {nr.sspViewName(k, s) for k, _ in nr.SSP_OBLIQUE_VIEWS for s in (nr.SSP_MAIN, nr.SSP_LOW)} \
        == set(nr.sspViewTags()) | {nr.TABLE_VIEW}
    assert nr.sspViewTags()[nr.sspViewName("Top", nr.SSP_LOW)] == (nr.SSP_LOW, "Top")
    dualLow = xml.dom.minidom.parseString(nr.layoutXml(nr.LAYOUT_DUAL_LOW, ' name="main"'))
    floating = [l for l in dualLow.getElementsByTagName("layout") if l.getAttribute("dockable") == "true"]
    assert len(floating) == 1 and len(floating[0].getElementsByTagName("view")) == 16
    for layoutId in nr.LAYOUT_IDS:          # only the table's splitter: the views keep equal sizes
        # (the unfolded brain: also the rows 1 : 3 and the four equal columns of each row)
        assert nr.layoutXml(layoutId).count('split="true"') == {nr.LAYOUT_PEEL: 4, nr.LAYOUT_DUAL_PEEL: 4}.get(
            layoutId, 1)
        tags = [v.getAttribute("singletontag")
                for v in xml.dom.minidom.parseString(nr.layoutXml(layoutId, ' name="main"')).getElementsByTagName("view")]
        assert len(tags) == len(set(tags)), layoutId          # a singleton view once
        # the region table: on the right when wanted (in the main window of the dual layouts), else none
        assert nr.TABLE_VIEW in nr.layoutXml(layoutId, ' name="main"')
        bare = nr.layoutXml(layoutId, ' name="main"', table=False)
        assert nr.TABLE_VIEW not in bare
        xml.dom.minidom.parseString(bare)
        if layoutId in nr.DUAL_LAYOUTS:
            assert bare.startswith('<viewports><layout name="main" ')
    assert not nr.tableByDefault(nr.LAYOUT_PEEL) and nr.tableByDefault(nr.LAYOUT_SINGLE)
    assert not nr.tableByDefault(nr.LAYOUT_SINGLE, False)
    cuts = xml.dom.minidom.parseString(nr.layoutXml(nr.LAYOUT_CUTS))
    columns = [l for l in cuts.getElementsByTagName("layout") if l.getAttribute("type") == "vertical"]
    assert [len(c.getElementsByTagName("view")) for c in columns] == [3, 3, 3, 3, 2]
    firstRow = [c.getElementsByTagName("view")[0].getAttribute("singletontag") for c in columns]
    assert firstRow == [nr.sliceViewName(nr.PET_ROW, "Axial"), nr.sliceViewName(nr.SCORE_ROW, "Axial"),
                        nr.cutViewName("Axial", "LAS"), nr.cutViewName("Axial", "RAS"), nr.sspViewName("LeftAntSup")]
    assert nr.cutViewTags()[nr.cutViewName("Sagittal", "RAS")] == ("Sagittal", "RAS", nr.SSP_MAIN)
    assert nr.cutViewName("Axial", "LAS") == nr.VIEW_PREFIX + "CutAxialLAS"         # the main set's names kept
    cutsLow = xml.dom.minidom.parseString(nr.layoutXml(nr.LAYOUT_CUTS_LOW))
    lowColumns = [l for l in cutsLow.getElementsByTagName("layout") if l.getAttribute("type") == "vertical"]
    assert [c.getElementsByTagName("view")[0].getAttribute("singletontag") for c in lowColumns][2:] == [
        nr.cutViewName("Axial", "LAS", nr.SSP_LOW), nr.cutViewName("Axial", "RAS", nr.SSP_LOW),
        nr.sspViewName("LeftAntSup", nr.SSP_LOW)]
    assert nr.sspViewTags()[nr.sspViewName("RightAntSup", nr.SSP_LOW)] == (nr.SSP_LOW, "RightAntSup")
    assert not nr.tableByDefault(nr.LAYOUT_CUTS_LOW)

    def monitors(layoutId):
        """(main window tags, second screen tags) of a dual layout."""
        document = xml.dom.minidom.parseString(nr.layoutXml(layoutId, ' name="main"'))
        main, second = [l for l in document.documentElement.childNodes if l.nodeName == "layout"]
        return ([v.getAttribute("singletontag") for v in main.getElementsByTagName("view")],
                [v.getAttribute("singletontag") for v in second.getElementsByTagName("view")])
    single = [v.getAttribute("singletontag")
              for v in xml.dom.minidom.parseString(nr.layoutXml()).getElementsByTagName("view")]
    for layoutId, cutSet in ((nr.LAYOUT_DUAL_CUTS, nr.SSP_MAIN), (nr.LAYOUT_DUAL_CUTS_LOW, nr.SSP_LOW)):
        main, second = monitors(layoutId)
        assert len(main) == 7 and nr.TABLE_VIEW in main         # the slices and the table
        assert len(second) == 8 and set(second) == {nr.cutViewName(o, s, cutSet) for o, _ in nr.ORIENTATIONS
                                                     for s, _, _ in nr.CUT_SIDES} | {
            nr.sspViewName(k, cutSet) for k, _ in nr.SSP_OBLIQUE_VIEWS}
    main, second = monitors(nr.LAYOUT_DUAL_PEEL)
    assert sorted(main) == sorted(single)           # the single monitor layout, the table in it
    assert set(second) == set(nr.peelViewTags()) | set(nr.peelSliceTags())      # no superior 3D-SSP: in the main
    assert nr.layoutXml(nr.LAYOUT_DUAL_PEEL, peelGrid=True).count('split="true"') == 6
    main, second = monitors(nr.LAYOUT_DUAL_LOWMAP)
    assert sorted(main) == sorted(single)
    assert second == [nr.sspViewName(k, nr.SSP_LOW) for k, _ in nr.SSP_VIEWS] + [nr.peelViewName(nr.LOW_ROW, "Map")]
    assert set(nr.PEEL_LAYOUTS) <= set(nr.LAYOUT_IDS) and set(nr.DUAL_LAYOUTS) <= set(nr.LAYOUT_IDS)
    assert [k for k in nr.LAYOUT_IDS if k in nr.DUAL_LAYOUTS][0] == nr.LAYOUT_DUAL_LOW     # the duals after the singles
    assert all(k in nr.DUAL_LAYOUTS for k in nr.LAYOUT_IDS[nr.LAYOUT_IDS.index(nr.LAYOUT_DUAL_LOW):])
    assert nr.sspViewTags()[nr.sspViewName("RightAntSup")] == (nr.SSP_MAIN, "RightAntSup")
    peelLayout = xml.dom.minidom.parseString(nr.layoutXml(nr.LAYOUT_PEEL))
    peelTags = [v.getAttribute("singletontag") for v in peelLayout.getElementsByTagName("view")]
    assert len(peelTags) == 9 and nr.TABLE_VIEW in peelTags and nr.sspViewName("Top") in peelTags
    assert set(peelTags) == set(nr.peelViewTags()) | set(nr.peelSliceTags()) | {nr.sspViewName("Top"), nr.TABLE_VIEW}
    assert nr.peelViewTags()[nr.peelViewName(nr.SCORE_ROW, "Map")] == (nr.SCORE_ROW, "Map")
    grid = nr.layoutXml(nr.LAYOUT_PEEL, peelGrid=True)        # the wide maps 2 x 2, the 4 columns still on the top
    gridTags = [v.getAttribute("singletontag") for v in xml.dom.minidom.parseString(grid).getElementsByTagName("view")]
    assert sorted(gridTags) == sorted(peelTags) and grid.count('split="true"') == 6
    assert gridTags[:4] == [nr.peelSliceName(o) for o in nr.PEEL_SLICES] + [nr.sspViewName("Top")]
    assert gridTags[4:8] == [nr.peelViewName(row, "Map") for row, _ in nr.PEEL_ROWS]
    assert [row for row, _ in nr.PEEL_ROWS] == [nr.PET_ROW, nr.FUSION_ROW, nr.SCORE_ROW, nr.LOW_ROW]   # no MR map
    assert nr.layoutXml(nr.LAYOUT_SINGLE, peelGrid=True) == nr.layoutXml(nr.LAYOUT_SINGLE)
    assert nr.TABLE_VIEW in [v.getAttribute("singletontag") for v in cuts.getElementsByTagName("view")]
    plain = xml.dom.minidom.parseString(nr.layoutXml(nr.LAYOUT_SSP_LOW, medial=False))
    plainTags = [v.getAttribute("singletontag") for v in plain.getElementsByTagName("view")]
    assert len(plainTags) == 13 and nr.sspViewName("LeftMedial") not in plainTags      # 2 x (2 x 3) and the table
    assert nr.sspViews(False)[1] == 3 and len(nr.sspViews(False)[0]) == 6
    assert nr.defaultLayout(2) == nr.LAYOUT_DUAL_LOW and nr.defaultLayout(1) == nr.LAYOUT_SINGLE


def test_fastBrightnessColors_matches_brightnessColors():
    rng = np.random.default_rng(1)
    scores = (rng.standard_normal((6, 7, 8)) * 3).astype(np.float32)
    scores[0, 0, 0] = np.nan
    brightness = rng.random((6, 7, 8)).astype(np.float32)
    x = np.linspace(0, 1, 256)
    rgba = np.stack([x, x ** 2, 1 - x, np.ones(256)], axis=1)
    slow = nr.brightnessColors(scores, brightness, rgba, 4.0)
    quantized = nr.quantizedBrightness(scores, brightness)
    fast = nr.fastBrightnessColors(quantized, rgba, 4.0)
    assert fast.shape == slow.shape and fast.dtype == np.uint8
    assert np.abs(fast.astype(int) - slow.astype(int)).max() <= 3
    out = np.zeros_like(slow)
    nr.fastBrightnessColors(quantized, rgba, 2.0, low=-1.0, out=out)
    assert np.array_equal(out, nr.fastBrightnessColors(quantized, rgba, 2.0, low=-1.0))


def test_region_mask_box_matches_full_arrays():
    rng = np.random.default_rng(3)
    shape = (12, 14, 16)
    values = rng.normal(size=shape).astype(np.float32)
    values[2, 3, 4] = np.nan
    full = {}
    for name, box in (("A L", (slice(1, 5), slice(2, 9), slice(3, 7))), ("B R", (slice(6, 11), slice(0, 4), slice(9, 16))),
                      ("C", (slice(0, 12), slice(5, 7), slice(0, 2)))):
        mask = np.zeros(shape, dtype=bool)
        mask[box] = rng.random(mask[box].shape) > 0.3
        full[name] = mask
    full["Empty"] = np.zeros(shape, dtype=bool)
    boxed = {name: nr.RegionMask.fromArray(mask) for name, mask in full.items()}
    assert boxed["Empty"].box is None and not boxed["Empty"].any()
    for name in full:
        assert np.array_equal(np.asarray(boxed[name], dtype=bool), full[name])
    a, b = nr.regionMeans(values, full), nr.regionMeans(values, boxed)
    assert list(a) == list(b)
    assert all((math.isnan(a[k]) and math.isnan(b[k])) or a[k] == b[k] for k in a)       # the same values, bit for bit
    assert np.array_equal(nr.unionMask(full, shape), nr.unionMask(boxed, shape))
    deep = np.ones(shape, dtype=bool)                   # the centrum semiovale is no part of the 3D-SSP brain
    assert np.array_equal(nr.unionMask(dict(full, **{"Centrum Semiovale R": deep}), shape), nr.unionMask(full, shape))
    la, lb = nr.labelMap(full, shape), nr.labelMap(boxed, shape)
    assert la[1] == lb[1] and np.array_equal(la[0], lb[0])
    assert nr.masksSignature(full) == nr.masksSignature(boxed)
    approx = nr.approximateRegions(values, values, boxed)
    assert approx["A L"][0] == a["A L"]
    with pytest.raises(ValueError):
        nr.regionMeans(values[:-1], boxed)


def test_region_score_noise_sd():
    # a region made of the reference voxels: ratio 1 in every normal, SD only rounding noise -> no score
    assert nr.regionScore(1.0000002, 1.0000000047, 5.94e-08, 114, nr.SCORE_T) is None
    assert nr.regionScore(1.05, 1.0, 0.027, 114, nr.SCORE_Z) == pytest.approx(0.05 / 0.027)


def test_isReferenceRegion_atlas_region():
    from NeuroPETLib import normaldb
    assert nr.isReferenceRegion("Cerebellum Whole", normaldb.REF_ATLAS, "Cerebellum Whole")
    assert nr.isReferenceRegion("Pons L", normaldb.REF_ATLAS, "Pons")
    assert not nr.isReferenceRegion("Brainstem (except pons) R", normaldb.REF_ATLAS, "Pons")


def test_age_regression_review():
    rng = np.random.default_rng(5)
    ages = rng.uniform(25, 80, 30)
    values = {f"s{i}": {"ACC": 1.6 - 0.005 * a + rng.normal(0, 0.04), "Pons": 1.0} for i, a in enumerate(ages)}
    groups = {normaldb.MASTER: {"name": "Master", "ids": list(values)},
              normaldb.AGE_REGRESSION: {"name": "Age regression", "ids": list(values),
                                        "ages": {f"s{i}": a for i, a in enumerate(ages)}}}
    stats = nr.regionStatistics(values, groups)
    entry = stats[normaldb.AGE_REGRESSION]["regions"]["ACC"]
    assert len(entry) == 8 and entry[3] < 0 and entry[4] > 0.5
    young, old = nr.adjustRegions(stats[normaldb.AGE_REGRESSION]["regions"], 30), \
        nr.adjustRegions(stats[normaldb.AGE_REGRESSION]["regions"], 78)
    assert old["ACC"][0] < young["ACC"][0] and len(old["ACC"]) == 3
    assert old["ACC"][1] > young["ACC"][1] * 0.99         # the wider prediction interval away from the mean age
    assert nr.adjustRegions({"x": [1.0, 0.1, 5]}, 50) == {"x": [1.0, 0.1, 5]}
    table = nr.regressionTable(stats)
    assert table.startswith("region;n;") and "ACC;30;" in table
    assert nr.regressionTable({normaldb.MASTER: stats[normaldb.MASTER]}) == ""
    # maps
    model = {"n": 30, "meanAge": float(ages.mean()), "sxx": float(((ages - ages.mean()) ** 2).sum())}
    mean, sd = nr.adjustMaps(np.ones(3), np.full(3, 0.1), np.full(3, -0.005), model, ages.mean() + 10)
    assert mean == pytest.approx(np.full(3, 0.95)) and np.all(sd > 0.1)


def test_patient_group_regression():
    groups = {"master": {"name": "Master", "mean": "a", "sd": "b", "n": 10},
              normaldb.AGE_REGRESSION: {"name": "Age regression", "mean": "c", "sd": "d", "slope": "e", "n": 9,
                                        "model": {"n": 9, "meanAge": 50, "sxx": 900, "ageMin": 30, "ageMax": 70}}}
    header = {"ageRegression": True, "ageModel": "regression", "statistics": {"groups": groups}}
    assert nr.patientGroup(header, 60)[0] == normaldb.AGE_REGRESSION
    assert nr.patientGroup(header, None)[0] == normaldb.MASTER
    assert nr.patientGroup(dict(header, ageModel="none"), 60)[0] == normaldb.MASTER
    assert "extrapolated" in nr.regressionNote(header, 85) and nr.regressionNote(header, 60) == ""
    assert "mean age" in nr.regressionNote(header, None)
    assert nr.groupTitle(normaldb.AGE_REGRESSION) == "Age regression"


def test_layout_mr_row():
    """FastSurfer regions: the MR slices on top of the PET and the scores (3 x 3 slices, Burak 2026-12-17)."""
    def tags(layoutId, **kwargs):
        return [v.getAttribute("singletontag") for v in xml.dom.minidom.parseString(
            nr.layoutXml(layoutId, ' name="main"', **kwargs)).getElementsByTagName("view")]
    slices = tags(nr.LAYOUT_SLICES, mrRow=True)
    assert len(slices) == 10        # 3 x 3 slices and the table
    expected = [nr.sliceViewName(row, o) for row in (nr.MR_ROW, nr.PET_ROW, nr.SCORE_ROW) for o, _ in nr.ORIENTATIONS]
    assert slices[:9] == expected
    assert nr.sliceRowKeys() == (nr.PET_ROW, nr.SCORE_ROW)
    for layoutId in nr.LAYOUT_IDS:
        withMr, without = tags(layoutId, mrRow=True), tags(layoutId)
        assert len(withMr) == len(set(withMr)), layoutId
        mr = [t for t in withMr if t.startswith(nr.VIEW_PREFIX + nr.MR_ROW)]
        hasSlices = nr.sliceViewName(nr.PET_ROW, "Axial") in without
        assert len(mr) == (3 if hasSlices else 0), layoutId
        assert len(withMr) - len(without) == len(mr), layoutId
    assert 'viewlabel" action="default">MA<' in nr.layoutXml(nr.LAYOUT_SLICES, mrRow=True)

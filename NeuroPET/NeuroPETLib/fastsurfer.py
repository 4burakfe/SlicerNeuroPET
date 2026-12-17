"""FastSurfer regions in the Neuro workflows (Burak 2026-12-16): the patient's own brain regions from the T1 by the
DeepNeuroSeg extension (SlicerDeepNeuroSeg, FastSurferVINN) instead of an atlas in a template space.

Two parts:

    the link        DeepNeuroSeg is found the way PET4D is (requireBaseExtension), but it is NOT a dependency of this
                    extension yet (EXTENSION_DEPENDS later): without it the FastSurfer choice is off and says why.
                    available(), unavailableReason(), segLogic() (its DeepNeuroSegLogic), segModule().
    the regions     the region method of a workflow / database ('atlas' or 'fastsurfer'), the FastSurfer region table
                    (FreeSurfer numbers, 'X L' / 'X R' names), its reference regions, the volumes of the structures
                    (numpy only; the tests run without Slicer).

A FastSurfer database (header "regionMethod": "fastsurfer") stores no voxel maps: the subjects' regional values and the
volumes of their structures (mL, in their own T1). The regions are the FastSurfer labels as they are (the database's
regions are locked to them); the normalization is not used.
"""

import json
import os
import sys

import numpy as np

# --- the region method ---------------------------------------------------------------------------------------------
ATLAS, FASTSURFER = "atlas", "fastsurfer"
REGION_METHODS = ((ATLAS, "Atlas (normalization to a template space)"),
                  (FASTSURFER, "FastSurfer (the patient's own T1 MR)"))
REGION_METHOD_TITLES = {ATLAS: "Atlas", FASTSURFER: "FastSurfer"}
METHOD_NAME = "FastSurferVINN"
# the region atlas key of a FastSurfer database (normaldb.isRegionAtlas: '<segmentation>:<grouping>')
REGION_ATLAS = METHOD_NAME + ":regions"
REGIONS_TITLE = "FastSurferVINN (DKT cortex + subcortical, the patient's T1)"
# defaults (Burak 2026-12-16): the cortex not grown (the regions as FastSurfer drew them, as FreeSurfer-based PET
# studies use them; growing into the sulcal CSF lowers the means more the wider the sulci), the cerebellar cortex
# the reference
DEFAULT_CORTEX_GROW_MM = 0.0
# the review's 3D views (Burak 2026-12-16), whatever the cortex growth: the brain surface of the 3D-SSP and the
# unfolded brain made of the whole FastSurfer brain (cortex, white matter, subcortical structures: the thin cortical
# ribbon alone showed holes), optionally with the sulci closed by this distance (dilation then erosion), and
# the map projected on it smoothed by a Gaussian of this FWHM; display only, the regional values do not change
DEFAULT_SURFACE_CLOSING_MM = 0.0         # Burak 2026-12-16: off (the whole brain is enough); 3 mm tried
DEFAULT_SSP_FWHM_MM = 2.0
CSF_LABEL = 24                          # FreeSurfer 'CSF' (around the brainstem): not brain
DEFAULT_GROW_INTO = "outside"           # DeepNeuroSeg GROW_OUTSIDE
DEFAULT_REFERENCE = "Cerebellum cortex"
DEFAULT_REFERENCE_EROSION_MM = 0.0
# reference-only regions (several structures, sides merged): [(name, member regions)]
REFERENCE_GROUPS = (("Cerebellum whole", ("Cerebellum cortex", "Cerebellum white matter")),)
# the structures of FastSurferVINN's aparc.DKTatlas+aseg with the sides merged (DeepNeuroSeg's display names), for
# the lists made without DeepNeuroSeg (the Database Manager's reference region)
STRUCTURES = (
    "Cerebral white matter", "Lateral ventricle", "Inferior lateral ventricle", "Cerebellum white matter",
    "Cerebellum cortex", "Thalamus", "Caudate", "Putamen", "Pallidum", "3rd ventricle", "4th ventricle", "Brain stem",
    "Hippocampus", "Amygdala", "CSF", "Accumbens", "Ventral diencephalon", "Choroid plexus", "WM hypointensities",
    "Caudal anterior cingulate", "Caudal middle frontal", "Cuneus", "Entorhinal", "Fusiform", "Inferior parietal",
    "Inferior temporal", "Isthmus cingulate", "Lateral occipital", "Lateral orbitofrontal", "Lingual",
    "Medial orbitofrontal", "Middle temporal", "Parahippocampal", "Paracentral", "Pars opercularis", "Pars orbitalis",
    "Pars triangularis", "Pericalcarine", "Postcentral", "Posterior cingulate", "Precentral", "Precuneus",
    "Rostral anterior cingulate", "Rostral middle frontal", "Superior frontal", "Superior parietal",
    "Superior temporal", "Supramarginal", "Transverse temporal", "Insula")
# where the cortex grows (DeepNeuroSeg GROW_INTO: pipeline.GROW_OUTSIDE / GROW_OUTSIDE_WM)
GROW_INTO = (("outside", "Outside the brain (sulcal CSF)"), ("outsideWm", "Outside and into the white matter"))
# the T1 contrast the method needs
CONTRAST = "T1"
# header / node keys
HEADER_METHOD = "regionMethod"
HEADER_SETTINGS = "fastSurfer"          # {"cortexGrowMm", "growInto", "weights"} of a FastSurfer database
VOLUMES_FILE_SUFFIX = "_volumes.csv"
REGION_VALUES_FILE_SUFFIX = "_regional_values.csv"


def regionMethod(header):
    """ATLAS or FASTSURFER of a database header (or a dict with "regionMethod"); older headers: ATLAS."""
    value = str((header or {}).get(HEADER_METHOD) or ATLAS).strip().lower()
    return FASTSURFER if value == FASTSURFER else ATLAS


def isFastSurfer(header):
    return regionMethod(header) == FASTSURFER


def regionMethodTitle(method):
    if isinstance(method, dict):
        method = regionMethod(method)
    return REGION_METHOD_TITLES.get(method or ATLAS, str(method))


def fastSurferSettings(header):
    """{"cortexGrowMm", "growInto", "referenceErosionMm"} of a FastSurfer database (defaults where not given)."""
    stored = dict((header or {}).get(HEADER_SETTINGS) or {})
    try:
        grow = float(stored.get("cortexGrowMm", DEFAULT_CORTEX_GROW_MM))
    except (TypeError, ValueError):
        grow = DEFAULT_CORTEX_GROW_MM
    return {"cortexGrowMm": grow, "growInto": stored.get("growInto") or DEFAULT_GROW_INTO,
            "weights": stored.get("weights") or ""}


def methodFits(method, header):
    """Whether a database (header; None: no database) can be used with the region method: an atlas workflow with
    atlas databases, a FastSurfer workflow with FastSurfer databases."""
    return header is None or regionMethod(header) == (method or ATLAS)


# --- the regions ---------------------------------------------------------------------------------------------------
def regionEntries(labelRows, present=None):
    """[(FreeSurfer number, 'X L' name, (r, g, b) 0-1)] of DeepNeuroSeg's label rows (number, FreeSurfer name, display
    name, (r, g, b) 0-255), the background left out; present: only these numbers (the labels of the patient)."""
    wanted = None if present is None else {int(v) for v in present}
    out = []
    for number, _, display, (r, g, b) in labelRows:
        if int(number) == 0 or (wanted is not None and int(number) not in wanted):
            continue
        out.append((int(number), str(display), (r / 255.0, g / 255.0, b / 255.0)))
    return out


def mergedName(name):
    """'Putamen L' -> 'Putamen' (the sides merged)."""
    name = str(name or "").strip()
    return name[:-2].rstrip() if name[-2:] in (" L", " R") else name


def regionValues(entries, name):
    """The numbers of a region (sides merged) or of a reference group, [] when (a part of) it is not there."""
    base = str(name or "").strip().lower()
    values = [v for v, n, _ in entries if n.strip().lower() in (base, base + " l", base + " r")]
    if values:
        return values
    for group, members in REFERENCE_GROUPS:
        if group.lower() == base:
            parts = [regionValues(entries, m) for m in members]
            return sorted({v for p in parts for v in p}) if parts and all(parts) else []
    return []


def referenceNames(entries):
    """The reference regions offered: the regions with the sides merged (sorted), then the reference groups whose
    members are all there; the default (cerebellar cortex) first."""
    names = sorted({mergedName(n) for _, n, _ in entries}, key=str.lower)
    names += [g for g, _ in REFERENCE_GROUPS if regionValues(entries, g) and g not in names]
    if DEFAULT_REFERENCE in names:
        names.remove(DEFAULT_REFERENCE)
        names.insert(0, DEFAULT_REFERENCE)
    return names


def defaultReferenceNames():
    """referenceNames() of all the FastSurfer structures (without DeepNeuroSeg)."""
    return referenceNames([(i + 1, f"{name} L", (0, 0, 0)) for i, name in enumerate(STRUCTURES)])


def referenceGroups():
    """REFERENCE_GROUPS as base.loadRegions takes them: [(name, [members])]."""
    return [(name, list(members)) for name, members in REFERENCE_GROUPS]


def voxelMl(vox2ras):
    return abs(float(np.linalg.det(np.asarray(vox2ras, dtype=float)[:3, :3]))) / 1000.0


def dilatedMask(mask, ijkToRas, dilateMm):
    """Registration brain mask (NeuroWorkflowLib.brainreg): uint8 copy of the bool mask [k, j, i] grown by dilateMm (distance on the voxel grid's spacing)."""
    mask = np.asarray(mask, dtype=bool)
    if dilateMm <= 0 or not mask.any():
        return mask.astype(np.uint8)
    from scipy import ndimage
    spacing = np.linalg.norm(np.asarray(ijkToRas, dtype=float)[:3, :3], axis=0)      # i, j, k
    sampling = (spacing[2], spacing[1], spacing[0])                                   # the array's k, j, i
    # only the box around the mask grown by the dilation (a 256^3 distance transform is avoided where it can be)
    pad = [int(np.ceil(dilateMm / s)) + 1 for s in sampling]
    where = np.argwhere(mask)
    low = np.maximum(where.min(axis=0) - pad, 0)
    high = np.minimum(where.max(axis=0) + 1 + np.asarray(pad), mask.shape)
    box = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    distance = ndimage.distance_transform_edt(~mask[box], sampling=sampling)
    out = np.zeros(mask.shape, dtype=np.uint8)
    out[box] = distance <= dilateMm
    return out


def closedBrain(labels, ijkToRas, closingMm):
    """bool [k, j, i]: the FastSurfer brain (every label but the background and the CSF) with the sulci closed by
    closingMm (dilation then erosion: the outer surface not grown) and its holes filled; the review's 3D-SSP surface."""
    from scipy import ndimage
    labels = np.asarray(labels)
    brain = (labels > 0) & (labels != CSF_LABEL)
    if not brain.any():
        return brain
    if closingMm and closingMm > 0:
        spacing = np.linalg.norm(np.asarray(ijkToRas, dtype=float)[:3, :3], axis=0)      # i, j, k
        sampling = (spacing[2], spacing[1], spacing[0])                                   # the array's k, j, i
        pad = [int(np.ceil(closingMm / s)) + 2 for s in sampling]
        where = np.argwhere(brain)
        low = where.min(axis=0)
        high = where.max(axis=0) + 1
        box = np.pad(brain[tuple(slice(int(a), int(b)) for a, b in zip(low, high))], [(p, p) for p in pad])
        dilated = ndimage.distance_transform_edt(~box, sampling=sampling) <= closingMm
        closed = ndimage.distance_transform_edt(dilated, sampling=sampling) > closingMm
        closed |= box
        inner = closed[tuple(slice(p, -p) for p in pad)]
        brain = brain.copy()
        brain[tuple(slice(int(a), int(b)) for a, b in zip(low, high))] |= inner
    return ndimage.binary_fill_holes(brain)


# --- the head's orientation from the regions (the 3D views of the patient's own brain turned upright) ----------------
# each FastSurfer label's centroid (RAS mm) and volume (mL) on the MNI ICBM 2009c symmetric T1 (FastSurferVINN v2.0.0
# run on the template, aparc.DKTatlas+aseg.deep): the standard orientation the patient's centroids are fitted to
MNI_CENTROIDS = {
    2: (-28.9, -18.6, 18.7, 342.79),
    4: (-14.2, -14.8, 14.1, 9.05),
    5: (-32.0, -17.3, -16.4, 0.36),
    7: (-18.6, -55.0, -34.0, 20.77),
    8: (-25.1, -62.3, -37.2, 77.81),
    10: (-12.3, -18.3, 6.5, 12.01),
    11: (-13.4, 10.4, 9.6, 5.15),
    12: (-26.3, 1.5, -0.2, 6.93),
    13: (-20.8, -4.0, -1.5, 2.77),
    14: (-0.0, -11.4, -3.6, 1.16),
    15: (-0.2, -45.1, -35.2, 2.52),
    16: (-0.1, -30.9, -33.9, 30.13),
    17: (-25.9, -21.8, -14.3, 6.20),
    18: (-23.1, -4.3, -19.9, 2.23),
    24: (0.0, -19.7, 8.8, 1.46),
    26: (-8.4, 11.6, -8.0, 0.77),
    28: (-10.7, -14.9, -10.8, 6.12),
    31: (-20.2, -29.9, 11.1, 0.84),
    41: (28.7, -18.8, 18.7, 343.49),
    43: (14.3, -14.8, 13.9, 9.31),
    44: (30.8, -14.3, -17.6, 0.35),
    46: (17.7, -55.2, -34.3, 19.98),
    47: (25.0, -62.3, -37.2, 78.26),
    49: (11.6, -18.1, 6.6, 11.05),
    50: (13.4, 10.5, 9.5, 5.20),
    51: (26.3, 1.6, -0.2, 7.07),
    52: (20.7, -4.2, -1.3, 2.84),
    53: (25.8, -22.3, -13.8, 6.29),
    54: (23.1, -4.1, -20.1, 2.31),
    58: (8.2, 11.5, -8.1, 0.96),
    60: (10.4, -14.8, -10.7, 6.15),
    63: (19.4, -27.7, 10.8, 0.83),
    77: (-3.1, 4.2, 18.4, 0.94),
    1002: (-6.0, 19.2, 31.6, 4.32),
    1003: (-37.3, 12.5, 47.7, 10.20),
    1005: (-9.3, -79.5, 23.3, 5.71),
    1006: (-24.1, -5.6, -32.5, 2.37),
    1007: (-35.9, -47.4, -19.8, 11.64),
    1008: (-43.3, -68.9, 33.5, 15.51),
    1009: (-48.4, -26.7, -29.4, 16.05),
    1010: (-7.4, -45.6, 19.4, 3.63),
    1011: (-33.0, -87.4, 1.7, 13.96),
    1012: (-23.2, 35.8, -18.9, 12.35),
    1013: (-13.8, -68.7, -5.5, 8.91),
    1014: (-5.2, 36.6, -18.4, 6.64),
    1015: (-57.9, -27.9, -11.6, 21.66),
    1016: (-24.3, -30.9, -18.3, 2.71),
    1017: (-6.9, -25.1, 59.1, 6.38),
    1018: (-48.6, 15.4, 12.8, 6.20),
    1019: (-42.6, 32.1, -12.4, 3.02),
    1020: (-48.1, 32.5, 3.9, 6.53),
    1021: (-12.3, -80.9, 6.6, 2.37),
    1022: (-45.0, -22.6, 44.4, 13.97),
    1023: (-5.8, -19.2, 39.1, 4.67),
    1024: (-42.7, -7.0, 42.5, 17.11),
    1025: (-8.8, -58.6, 39.6, 13.52),
    1026: (-5.6, 36.0, 1.6, 4.25),
    1027: (-39.1, 43.5, 17.5, 15.79),
    1028: (-13.4, 36.8, 37.0, 37.57),
    1029: (-25.6, -63.0, 52.3, 14.71),
    1030: (-50.1, -8.5, -9.1, 24.07),
    1031: (-55.8, -36.3, 35.1, 14.60),
    1034: (-45.5, -19.6, 8.0, 1.60),
    1035: (-37.3, 2.9, -0.9, 8.43),
    2002: (4.7, 19.9, 27.7, 2.69),
    2003: (37.0, 12.5, 48.2, 9.73),
    2005: (8.4, -80.2, 22.7, 4.95),
    2006: (23.6, -6.3, -32.9, 2.15),
    2007: (35.8, -46.2, -20.2, 11.52),
    2008: (44.8, -67.0, 32.3, 18.07),
    2009: (48.3, -27.1, -28.9, 16.38),
    2010: (7.2, -45.4, 19.5, 3.48),
    2011: (33.2, -87.3, 1.2, 14.02),
    2012: (23.0, 35.9, -18.9, 12.21),
    2013: (13.8, -68.7, -5.4, 8.52),
    2014: (4.9, 36.1, -18.8, 6.09),
    2015: (58.2, -26.4, -12.5, 20.94),
    2016: (24.2, -31.8, -17.5, 2.77),
    2017: (7.0, -25.9, 58.5, 6.30),
    2018: (48.3, 15.5, 13.2, 6.17),
    2019: (42.9, 33.7, -13.1, 3.18),
    2020: (48.4, 32.5, 3.7, 6.60),
    2021: (11.4, -81.7, 6.3, 2.49),
    2022: (44.9, -22.7, 45.0, 13.88),
    2023: (5.6, -19.1, 39.0, 4.39),
    2024: (43.3, -6.7, 42.2, 17.03),
    2025: (9.0, -58.8, 39.2, 14.07),
    2026: (5.0, 34.9, 1.4, 3.43),
    2027: (39.1, 43.2, 18.2, 16.11),
    2028: (13.1, 35.7, 36.2, 40.79),
    2029: (25.5, -63.4, 52.0, 14.81),
    2030: (50.0, -7.2, -9.8, 23.17),
    2031: (55.5, -34.0, 34.4, 13.65),
    2034: (45.7, -19.3, 8.3, 1.45),
    2035: (37.2, 2.7, -0.7, 8.73),
}
DEFAULT_UPRIGHT = True                  # the FastSurfer 3D views turned to the standard orientation (display only)
ORIENTATION_MIN_LABELS = 20
ORIENTATION_MIN_ML = 0.3                # labels smaller than this (in the patient or the template) left out
ORIENTATION_MAX_DEGREES = 60.0          # a larger turn: the fit is not trusted (the views left as they are)
ORIENTATION_LEFT_OUT = (CSF_LABEL, 4, 5, 14, 15, 43, 44)     # CSF, ventricles: move with atrophy, not the head


def labelCentroids(labels, ijkToRas):
    """{label: (centroid RAS mm (3,), volume mL)} of the labels > 0 of a (k, j, i) label array."""
    labels = np.asarray(labels)
    m = np.asarray(ijkToRas, dtype=np.float64)
    k, j, i = np.nonzero(labels)
    if not len(k):
        return {}
    values = labels[k, j, i].astype(np.int64)
    found, index, counts = np.unique(values, return_inverse=True, return_counts=True)
    ijk = np.stack([i, j, k], axis=1).astype(np.float64)
    sums = np.stack([np.bincount(index, weights=ijk[:, t], minlength=len(found)) for t in range(3)], axis=1)
    centers = (sums / counts[:, None]) @ m[:3, :3].T + m[:3, 3]
    ml = voxelMl(m)
    return {int(label): (centers[n], float(counts[n]) * ml) for n, label in enumerate(found)}


def _fitRotation(p, q, w):
    """(R, scale, p centre, q centre) of the weighted similarity fit q ~ scale R (p - pc) + qc (Umeyama, no
    mirror)."""
    w = np.asarray(w, dtype=np.float64) / np.sum(w)
    pc = w @ p
    qc = w @ q
    a = p - pc
    b = q - qc
    h = (a * w[:, None]).T @ b                  # sum w a b^T
    u, sv, vt = np.linalg.svd(h)
    d = np.ones(3)
    d[2] = 1.0 if np.linalg.det(vt.T @ u.T) > 0 else -1.0
    rotation = vt.T @ np.diag(d) @ u.T
    variance = float(np.sum(w * np.sum(a * a, axis=1)))
    scale = float(np.sum(sv * d) / variance) if variance > 0 else 1.0
    return rotation, scale, pc, qc


def rotationAngles(rotation):
    """(about x: pitch, about y: roll, about z: yaw) degrees of a rotation (its rotation vector's components)."""
    r = np.asarray(rotation, dtype=np.float64)
    angle = float(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-9:
        return 0.0, 0.0, 0.0
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2.0 * np.sin(angle))
    return tuple(float(x) for x in np.degrees(angle) * axis)


def standardOrientation(labels, ijkToRas, reference=None):
    """The head's orientation from its FastSurfer regions: the rigid turn that brings the patient's label centroids
    (labels: FastSurfer labels (k, j, i), ijkToRas: to the RAS the views are drawn in) closest to the template's
    (reference: {label: (x, y, z, mL)}, MNI_CENTROIDS), weighted by the square root of the volume, outliers (more
    than 3 x the median distance) dropped once. {"rotation" (3 x 3: the patient's RAS directions to the standard
    ones), "center" (the patient's centroid), "standardCenter", "matrix" (4 x 4 rigid: patient RAS to standard),
    "scale", "degrees", "angles" (pitch, roll, yaw), "labels", "rmsMm"}; None with too few labels or a turn larger
    than ORIENTATION_MAX_DEGREES."""
    reference = MNI_CENTROIDS if reference is None else reference
    found = labelCentroids(labels, ijkToRas)
    keys = [k for k in sorted(found) if k in reference and k not in ORIENTATION_LEFT_OUT
            and found[k][1] >= ORIENTATION_MIN_ML and reference[k][3] >= ORIENTATION_MIN_ML]
    if len(keys) < ORIENTATION_MIN_LABELS:
        return None
    p = np.array([found[k][0] for k in keys], dtype=np.float64)
    q = np.array([reference[k][:3] for k in keys], dtype=np.float64)
    w = np.sqrt(np.array([reference[k][3] for k in keys], dtype=np.float64))
    rotation, scale, pc, qc = _fitRotation(p, q, w)
    distance = np.linalg.norm(scale * (p - pc) @ rotation.T + qc - q, axis=1)
    keep = distance <= max(3.0 * float(np.median(distance)), 3.0)
    if keep.sum() >= ORIENTATION_MIN_LABELS and not keep.all():
        p, q, w = p[keep], q[keep], w[keep]
        rotation, scale, pc, qc = _fitRotation(p, q, w)
        distance = np.linalg.norm(scale * (p - pc) @ rotation.T + qc - q, axis=1)
    degrees = float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))))
    if degrees > ORIENTATION_MAX_DEGREES:
        return None
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = qc - rotation @ pc
    return {"rotation": rotation, "center": pc, "standardCenter": qc, "matrix": matrix, "scale": scale,
            "degrees": degrees, "angles": rotationAngles(rotation), "labels": int(len(p)),
            "rmsMm": float(np.sqrt(np.mean(distance ** 2)))}


def orientationNote(orientation):
    """The review's note on the turn of the 3D views."""
    pitch, roll, yaw = orientation["angles"]
    return (f"3D views turned upright from the FastSurfer regions: {orientation['degrees']:.0f} degrees (pitch "
            f"{pitch:+.0f}, roll {roll:+.0f}, yaw {yaw:+.0f}; {orientation['labels']} regions fitted to the MNI "
            f"template, RMS {orientation['rmsMm']:.1f} mm). Display only.")


def structureVolumes(labels, vox2ras, entries):
    """{region name: mL} of a label array (the structures as FastSurfer drew them, before any growth), every entry
    (0 when absent), plus the reference groups and the merged sides ('Putamen' = L + R) where they differ from a
    region's own name."""
    labels = np.asarray(labels)
    unit = voxelMl(vox2ras)
    counts = np.bincount(labels.ravel().astype(np.int64), minlength=max([v for v, _, _ in entries] + [0]) + 1)
    out = {name: float(counts[v]) * unit if v < len(counts) else 0.0 for v, name, _ in entries}
    for name in referenceNames(entries):
        if name not in out:
            out[name] = float(sum(counts[v] for v in regionValues(entries, name) if v < len(counts))) * unit
    return out


def segmentVolumes(volumes, referenceName, referenceSuffix):
    """{segment name: mL} for the segmentation (DynamicPETModeling SEGMENT_VOLUMES_ATTRIBUTE): the structures' volumes,
    the reference segment ('<name> (reference)') with the volume of its structures (before erosion)."""
    out = {k: round(float(v), 4) for k, v in volumes.items()}
    if referenceName and referenceName in volumes:
        out[referenceName + referenceSuffix] = round(float(volumes[referenceName]), 4)
    return out


def volumesJson(volumes):
    return json.dumps({k: round(float(v), 4) for k, v in volumes.items()}, sort_keys=True)


def readVolumesJson(text):
    try:
        return {str(k): float(v) for k, v in json.loads(text or "{}").items()}
    except (ValueError, TypeError, AttributeError):
        return {}


def volumesCsv(volumes, entries=None):
    """CSV text 'Region,Volume (mL)' (the regions in table order, then the merged / reference rows)."""
    order = [n for _, n, _ in entries] if entries else []
    names = order + sorted((n for n in volumes if n not in order), key=str.lower)
    lines = ["Region,Volume (mL)"]
    for name in names:
        if name in volumes:
            lines.append(f'"{name}",{float(volumes[name]):.4f}')
    return "\n".join(lines) + "\n"


def regionValuesCsv(suv, ratio=None, volumes=None, order=None):
    """CSV text 'Region,SUVmean,SUVR,Volume (mL)' of a static FastSurfer subject ({region: value} each; the SUVR and
    volume columns only when given), the regions in order (else by name)."""
    ratio, volumes = ratio or {}, volumes or {}
    names = [n for n in (order or []) if n in suv] + sorted((n for n in suv if n not in (order or [])), key=str.lower)
    header = ["Region", "SUVmean"] + (["SUVR"] if ratio else []) + (["Volume (mL)"] if volumes else [])
    lines = [",".join(header)]

    def number(value, digits=6):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return ""
        return f"{value:.{digits}g}" if value == value else ""

    for name in names:
        cells = [f'"{name}"', number(suv.get(name))]
        if ratio:
            cells.append(number(ratio.get(name)))
        if volumes:
            cells.append(number(volumes.get(name), 5))
        lines.append(",".join(cells))
    return "\n".join(lines) + "\n"


# --- the link to DeepNeuroSeg --------------------------------------------------------------------------------------
SEG_EXTENSION = "DeepNeuroSeg"
SEG_REPOSITORY = "SlicerDeepNeuroSeg"
SEG_MODULE = "DeepNeuroSeg"
SEG_PACKAGE = "DeepNeuroSegLib"
MODULE_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # this extension's modules


def _importable(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def segModuleFolders():
    """Folders that may hold DeepNeuroSeg.py and DeepNeuroSegLib, most likely first: the loaded module's, the
    additional module paths, the installed DeepNeuroSeg next to this installed extension and the DeepNeuroSeg folder of
    a SlicerDeepNeuroSeg clone next to the SlicerNeuroPET one."""
    folders = []
    try:
        import slicer
    except ImportError:
        slicer = None
    if slicer is not None:
        try:
            module = getattr(slicer.modules, SEG_MODULE.lower(), None)
            if module is not None and module.path:
                folders.append(os.path.dirname(str(module.path)))
        except Exception:       # noqa: BLE001 - only a lookup
            pass
        for settings in ("revisionUserSettings", "userSettings"):
            try:
                paths = getattr(slicer.app, settings)().value("Modules/AdditionalPaths") or []
                if isinstance(paths, str):
                    paths = [paths]
                folders.extend(str(p) for p in paths)
            except Exception:   # noqa: BLE001 - only a lookup
                pass
    parts = os.path.normpath(MODULE_FOLDER).split(os.sep)
    if len(parts) > 4 and parts[-2].lower().startswith("slicer-") and parts[-3] == "lib":
        folders.append(os.sep.join(parts[:-4] + [SEG_EXTENSION] + parts[-3:]))
    clones = os.path.dirname(os.path.dirname(MODULE_FOLDER))
    folders.append(os.path.join(clones, SEG_REPOSITORY, SEG_MODULE))
    return folders


def findSegModule():
    """The folder of DeepNeuroSeg (put on sys.path), None when it is not found."""
    for folder in segModuleFolders():
        if folder and os.path.isdir(os.path.join(folder, SEG_PACKAGE)) and \
                os.path.isfile(os.path.join(folder, SEG_MODULE + ".py")):
            if folder not in sys.path:
                sys.path.insert(0, folder)
            return folder
    return None


_UNAVAILABLE = ("FastSurfer needs the DeepNeuroSeg extension (SlicerDeepNeuroSeg): install it, or add its "
                "DeepNeuroSeg folder to the additional module paths, and restart Slicer.")


_SEG_MODULE = []      # the imported module, once found


def segModule():
    """The DeepNeuroSeg module (DeepNeuroSeg.py) imported; ImportError when DeepNeuroSeg is not there."""
    if _SEG_MODULE:
        return _SEG_MODULE[0]
    if findSegModule() is None and not _importable(SEG_MODULE):
        raise ImportError(_UNAVAILABLE)
    import importlib
    module = importlib.import_module(SEG_MODULE)
    _SEG_MODULE.append(module)
    return module


def available():
    try:
        segModule()
        return True
    except Exception:       # noqa: BLE001 - a missing or broken extension: the choice is off
        return False


def unavailableReason():
    """'' when DeepNeuroSeg can be used, else why not."""
    try:
        segModule()
        return ""
    except ImportError:
        return _UNAVAILABLE
    except Exception as error:      # noqa: BLE001 - shown to the user
        return f"The DeepNeuroSeg extension could not be loaded: {error}"


def segLogic():
    """A DeepNeuroSegLogic of DeepNeuroSeg."""
    return segModule().DeepNeuroSegLogic()

"""3D stereotactic surface projection (3D-SSP; Minoshima et al., J Nucl Med 1995) of the Static Neuro Review
(numpy + scipy, no Slicer).

    surface     the brain surface (the union of the regions, made in Slicer with VTK): its vertices (RAS mm), outward
                normals and triangles; for the medial views, the surfaces of the two hemispheres (the union cut at
                the midline, x = 0 in MNI space) after it, each vertex's part in "parts" (0 brain, 1 left, 2 right)
    projection  each vertex takes the maximum of a map along its inward normal, from the surface to DEPTH_MM (15 mm),
                sampled every STEP_MM with trilinear interpolation; the ray stops where it leaves the brain (the
                union of the regions, when given): no samples beyond it
    scores      Minoshima: every normal's map (smoothed as the voxel maps) is projected, and the patient's projection
                is scored against the vertex-wise mean / SD of the normals' projections (z, or the Crawford-Howell t);
                voxel: the voxel score map itself projected (the most extreme score along the normal), quicker and
                possible without the normals' projections, but not the same as the Minoshima scores
    statistics  the normals' vertex mean / SD per group in an .npz with the surface (stats/ssp.npz, made with the
                mean / SD maps; or on the fly, cached in the database's cache/)
"""

import hashlib
import json
import os
import zipfile
import zlib

import numpy as np

from . import neuroreview as nr

DEPTH_MM = 15.0
STEP_MM = 1.0
SOURCE_MINOSHIMA, SOURCE_VOXEL = "minoshima", "voxel"
SOURCES = ((SOURCE_MINOSHIMA, "Minoshima (normals' projections)"), (SOURCE_VOXEL, "Voxel score map projected"))
DEFAULT_SOURCE = SOURCE_MINOSHIMA
MAP_SCORE, MAP_PATIENT = "score", "patient"
MAPS = ((MAP_SCORE, "Score (z / t)"), (MAP_PATIENT, "Patient (projected values)"))
SSP_FILE = "stats/ssp.npz"
# the surface's version in the .npz meta: 4, contoured on a coarser grid (closed, in one piece; 3 was decimated and
# split again, its pieces' normals pointing in or out at random: a speckled surface), the hemispheres (medial
# views) only from regions with sides; 5 (2026-12-13), the hemispheres filled with the rest of the brain hull (the
# unlabelled middle cingulate / isthmus of CerebrA PET and merged regions such as Cerebellum Whole were holes on
# the medial views), cut at the midline; 6, that fill grown 2 mm (flush with the grown regions); an older
# stored surface is not used
SURFACE_VERSION = 6

PART_BRAIN, PART_LEFT, PART_RIGHT = 0, 1, 2
# camera of each view: (direction from the brain centre to the camera, view up), RAS; the medial views look at one
# hemisphere from the other side
CAMERAS = {
    "Top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "Bottom": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "Ant": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "Post": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "Left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "Right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "LeftMedial": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "RightMedial": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    # oblique (the cut 3D-SSP layout's uncut views): from the left / right anterior superior, the top up
    "LeftAntSup": ((-0.5773502692, 0.5773502692, 0.5773502692), (0.4082482905, -0.4082482905, 0.8164965809)),
    "RightAntSup": ((0.5773502692, 0.5773502692, 0.5773502692), (-0.4082482905, -0.4082482905, 0.8164965809)),
}
VIEW_PARTS = {"LeftMedial": PART_LEFT, "RightMedial": PART_RIGHT}       # the other views: PART_BRAIN


def offsets(depthMm=DEPTH_MM, stepMm=STEP_MM):
    """Distances (mm) sampled along the inward normal: 0, step, ..., depth."""
    count = int(np.floor(depthMm / stepMm + 1e-6))
    values = [i * stepMm for i in range(count + 1)]
    if values[-1] < depthMm - 1e-6:
        values.append(depthMm)
    return np.array(values, dtype=np.float64)


def sideLabels(key):
    """("R" / "L" on the left of the view, on the right) of a view whose screen left / right is the patient's right /
    left (the superior, inferior, anterior and posterior views, as their cameras are set); None for the others."""
    direction, up = CAMERAS[key]
    right = np.cross(-np.asarray(direction, np.float64), np.asarray(up, np.float64))     # VTK: the screen's right
    if abs(right[0]) < 0.9:
        return None
    return ("L", "R") if right[0] > 0 else ("R", "L")


def turned(vector, rotation=None):
    """A direction of the standard orientation in the RAS the surface lies in: rotation (3 x 3, the surface's RAS
    directions to the standard ones, e.g. the head's turn found from its FastSurfer regions) inverted; the vector
    itself without one."""
    v = np.asarray(vector, dtype=np.float64)
    return v if rotation is None else np.asarray(rotation, dtype=np.float64).T @ v


def camera(key, rotation=None):
    """(direction from the brain centre to the camera, view up) of the view key (CAMERAS), turned with the head
    (rotation: see turned) so that the views show it upright."""
    direction, up = CAMERAS[key]
    return turned(direction, rotation), turned(up, rotation)


def cutCamera(direction, rotation=None):
    """(unit direction from the brain centre to the camera, view up) of a cut view: up as near the superior as the
    direction allows; rotation: both turned with the head (see turned)."""
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    up = np.array([0.0, 0.0, 1.0]) - d[2] * d
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 1.0, 0.0]) - d[1] * d
    return turned(d, rotation), turned(up / np.linalg.norm(up), rotation)


def cutNormal(sliceNormal, cameraDirection):
    """The normal of a cut's plane pointing away from the camera: the side kept (vtkClipPolyData keeps the side the
    normal points to), the part of the brain between the plane and the camera cut off."""
    n = np.asarray(sliceNormal, dtype=np.float64)
    n = n / np.linalg.norm(n)
    return -n if float(np.dot(n, np.asarray(cameraDirection, np.float64))) > 0 else n


def cutFace(volume, mask, ijkToRas, normal, origin, colorize=None, holeColor=(0, 0, 0)):
    """The cut face of the brain at a plane: the voxels of mask (k, j, i) in the grid slice nearest the plane (the
    grid axis most along its normal), one quad each, lying in the plane, with the colors of volume (k, j, i, 3 uint8;
    or k, j, i values given to colorize, which returns their n x 3 uint8 colors); the holes of mask in the slice
    (ventricles, white matter out of the regions) filled with holeColor (None: left open). None when the plane misses
    the grid or no voxel of mask is in it. {"points": (m, 3) RAS, "quads": (q, 4), "colors": (q, 3) uint8}."""
    m = np.asarray(ijkToRas, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    columns = m[:3, :3]
    lengths = np.linalg.norm(columns, axis=0)
    axis = int(np.argmax(np.abs(normal @ columns) / np.where(lengths > 0, lengths, 1.0)))
    ijk = np.linalg.inv(m) @ np.append(np.asarray(origin, np.float64), 1.0)
    mask = np.asarray(mask, dtype=bool)
    shape = mask.shape[::-1]            # (i, j, k) sizes
    index = int(np.floor(ijk[axis] + 0.5))
    if index < 0 or index >= shape[axis]:
        return None
    others = [a for a in range(3) if a != axis]
    numpyAxis = 2 - axis
    cells = np.take(mask, index, axis=numpyAxis)          # the other two numpy axes, in (k, j, i) order
    values = np.take(np.asarray(volume), index, axis=numpyAxis)
    # the numpy axes left are the ijk axes others reversed: (rows, columns) = (others[1], others[0])
    if not cells.any():
        return None
    filled = cells
    if holeColor is not None:
        from scipy import ndimage
        filled = ndimage.binary_fill_holes(cells)
    rows, cols = np.nonzero(filled)
    picked = values[rows, cols]
    colors = colorize(picked) if colorize is not None else picked
    colors = np.array(colors, dtype=np.uint8).reshape(len(rows), 3)
    if holeColor is not None:
        colors[~cells[rows, cols]] = np.asarray(holeColor, dtype=np.uint8)
    a, b = others[1], others[0]
    width = cells.shape[1] + 1
    corner = np.stack([rows * width + cols, (rows + 1) * width + cols, (rows + 1) * width + cols + 1,
                       rows * width + cols + 1], axis=1)
    used, inverse = np.unique(corner.ravel(), return_inverse=True)
    r, c = np.divmod(used, width)
    points = np.zeros((len(used), 4))
    points[:, axis] = ijk[axis]         # on the plane itself (not the voxel centre): the cut's edge
    points[:, a] = r - 0.5
    points[:, b] = c - 0.5
    points[:, 3] = 1.0
    ras = (m @ points.T).T[:, :3]
    return {"points": ras, "quads": inverse.reshape(-1, 4), "colors": colors}


def viewPart(key):
    return VIEW_PARTS.get(key, PART_BRAIN)


def hemispheres(shape, ijkToRas, midlineX=0.0):
    """(left, right) boolean arrays (k, j, i) of a grid: the voxels with RAS x below / above midlineX."""
    m = np.asarray(ijkToRas, dtype=np.float64)
    k, j, i = (np.arange(n, dtype=np.float64) for n in shape)
    x = (m[0, 0] * i[None, None, :] + m[0, 1] * j[None, :, None] + m[0, 2] * k[:, None, None] + m[0, 3])
    x = np.broadcast_to(x, tuple(shape))
    return x < midlineX, x >= midlineX


def regionSide(name):
    """"L" / "R" of a region named with its side ("Precuneus L", "Pons R (reference)"), None for the others."""
    text = str(name or "").strip()
    if text.lower().endswith(nr.REFERENCE_MARK):
        text = text[:-len(nr.REFERENCE_MARK)].strip()
    side = text[-2:].upper()
    return side[1] if side in (" L", " R") else None


def hemisphereMasks(masks, shape, ijkToRas=None, hull=None):
    """(left, right) boolean arrays of the regions {name: mask} named with a side ("... L" / "... R"; the others
    left out; a voxel of both sides left): the hemispheres of the medial views. With ijkToRas (of the masks' grid) a
    bilateral reference region ("... (reference)", that replaces its regions of both sides) is split at the midline
    (RAS x >= 0 right) into both. hull (with ijkToRas): the whole brain (the regions with every CerebrA structure,
    brainHull); its voxels in no region with a side (merged regions such as Cerebellum Whole or Pons, brain left
    unlabelled by the region atlas such as CerebrA PET's middle cingulate and lower isthmus; this one grown
    FILL_GROW_MM out of the hull, as the regions were) are split at the midline into both, so the medial views show
    no holes where the regions leave the brain out. None for bilateral
    regions (no medial views: the brain is not cut at the midline)."""
    left = np.zeros(shape, dtype=bool)
    right = np.zeros(shape, dtype=bool)
    bilateral = []
    for name, mask in masks.items():
        side = regionSide(name)
        if side not in ("L", "R"):
            if ijkToRas is not None and str(name or "").strip().lower().endswith(nr.REFERENCE_MARK):
                bilateral.append(mask)
            continue
        target = left if side == "L" else right
        if isinstance(mask, nr.RegionMask):         # only its box (no whole-grid copy)
            if mask.box is not None:
                target[mask.box] |= mask.crop
        else:
            target |= np.asarray(mask, dtype=bool)
    if not left.any() or not right.any():
        return None
    matrix = np.asarray(ijkToRas, dtype=np.float64) if bilateral else None
    for mask in bilateral:
        if isinstance(mask, nr.RegionMask):
            if mask.box is None:
                continue
            box, crop = mask.box, mask.crop
        else:
            crop = np.asarray(mask, dtype=bool)
            box = tuple(slice(0, n) for n in crop.shape)
        k, j, i = np.ogrid[box]
        x = matrix[0, 0] * i + matrix[0, 1] * j + matrix[0, 2] * k + matrix[0, 3]
        left[box] |= crop & (x < 0)
        right[box] |= crop & (x >= 0)
    right &= ~left
    if hull is not None and ijkToRas is not None and np.shape(hull) == tuple(shape):
        hull = np.asarray(hull, dtype=bool)
        rest = hull & ~left & ~right
        if rest.any():
            # the brain no region holds (CerebrA PET's middle cingulate) grown FILL_GROW_MM out of the hull, as the
            # regions around it were grown: flush with them on the medial views, not a dent
            regions = np.zeros(shape, dtype=bool)
            for mask in masks.values():
                if isinstance(mask, nr.RegionMask):
                    if mask.box is not None:
                        regions[mask.box] |= mask.crop
                else:
                    regions |= np.asarray(mask, dtype=bool)
            rest |= growOutside(rest & ~regions, hull, ijkToRas, FILL_GROW_MM)
            west, east = hemispheres(shape, ijkToRas)
            left |= rest & west
            right |= rest & east
    return left, right


FILL_GROW_MM = 2.0      # the unlabelled brain filling the hemispheres grown as CerebrA PET's cingulate (2 mm)


def growOutside(seed, blocked, ijkToRas, mm):
    """The voxels within mm of seed (boolean (k, j, i) on the grid ijkToRas) that are not in blocked: seed grown
    outwards only (its own voxels and blocked left out)."""
    seed = np.asarray(seed, dtype=bool)
    out = np.zeros(seed.shape, dtype=bool)
    if mm <= 0 or not seed.any():
        return out
    from scipy import ndimage
    spacing = np.linalg.norm(np.asarray(ijkToRas, dtype=np.float64)[:3, :3], axis=0)[::-1]      # (k, j, i) mm
    margin = [int(np.ceil(mm / s)) + 1 for s in spacing]
    found = np.nonzero(seed)
    box = tuple(slice(max(0, int(a.min()) - m), min(n, int(a.max()) + m + 1))
                for a, m, n in zip(found, margin, seed.shape))
    distance = ndimage.distance_transform_edt(~seed[box], sampling=spacing)
    out[box] = (distance <= mm + 1e-6) & ~seed[box] & ~np.asarray(blocked, dtype=bool)[box]
    return out


def combine(brain, left=None, right=None):
    """One surface of the brain's and the hemispheres' surfaces (vertices after one another, "parts" per vertex)."""
    pieces = [(PART_BRAIN, brain)] + [(part, s) for part, s in ((PART_LEFT, left), (PART_RIGHT, right))
                                      if s is not None and len(s["points"])]
    points, normals, triangles, parts = [], [], [], []
    offset = 0
    for part, s in pieces:
        count = len(s["points"])
        points.append(np.asarray(s["points"], np.float64))
        normals.append(np.asarray(s["normals"], np.float64))
        triangles.append(np.asarray(s["triangles"], np.int64) + offset)
        parts.append(np.full(count, part, dtype=np.int8))
        offset += count
    return {"points": np.concatenate(points), "normals": np.concatenate(normals),
            "triangles": np.concatenate(triangles), "parts": np.concatenate(parts)}


def hasMedial(surface):
    """Whether a surface has both hemispheres' surfaces (the medial views)."""
    return hasPart(surface, PART_LEFT) and hasPart(surface, PART_RIGHT)


def openEdges(triangles):
    """Number of edges of a triangle mesh in one triangle only (0: closed; cracks or holes otherwise)."""
    triangles = np.asarray(triangles, dtype=np.int64)
    if not len(triangles):
        return 0
    edges = np.sort(np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts == 1))


def clippingRange(points, center, distance, margin=20.0):
    """(near, far) of a camera distance mm from center (parallel projection) that holds every point: the views
    otherwise drawn black or cut until the first interaction."""
    points = np.asarray(points, dtype=np.float64)
    radius = float(np.max(np.linalg.norm(points - np.asarray(center, np.float64), axis=1))) if len(points) else 100.0
    return max(0.1, distance - radius - margin), distance + radius + margin


def parts(surface):
    """The part of each vertex (all PART_BRAIN for a surface without hemispheres)."""
    found = surface.get("parts")
    return np.asarray(found, np.int8) if found is not None else np.zeros(len(surface["points"]), np.int8)


def hasPart(surface, part):
    return bool(np.any(parts(surface) == part))


def piece(surface, part):
    """(surface of one part, its vertex indices in the whole): the triangles of that part, renumbered."""
    index = np.flatnonzero(parts(surface) == part)
    renumber = np.full(len(surface["points"]), -1, dtype=np.int64)
    renumber[index] = np.arange(len(index))
    triangles = np.asarray(surface["triangles"], np.int64)
    keep = np.all(renumber[triangles] >= 0, axis=1) if len(triangles) else np.zeros(0, bool)
    return ({"points": np.asarray(surface["points"])[index], "normals": np.asarray(surface["normals"])[index],
             "triangles": renumber[triangles[keep]]}, index)


def labelBorders(points, triangles, labels):
    """The borders between the labels of a labelled surface as line segments: (points (m, 3), segments (k, 2) of
    point indices). In a triangle with two labels the segment joins the middles of its two edges with different
    labels at their ends; with three labels the three middles are joined to the triangle's centre."""
    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    labels = np.asarray(labels)
    empty = np.zeros((0, 3), np.float64), np.zeros((0, 2), np.int64)
    if not len(triangles):
        return empty
    corner = labels[triangles]
    cut = np.stack([corner[:, 0] != corner[:, 1], corner[:, 1] != corner[:, 2], corner[:, 2] != corner[:, 0]], axis=1)
    count = cut.sum(axis=1)
    if not count.any():
        return empty
    middles = 0.5 * (points[triangles] + points[triangles[:, [1, 2, 0]]])      # (n, 3 edges, 3)
    two = count == 2
    pair = middles[two][cut[two]].reshape(-1, 2, 3)                              # the two cut edges of each
    three = count == 3
    centre = points[triangles[three]].mean(axis=1)
    star = np.stack([middles[three], np.repeat(centre[:, None, :], 3, axis=1)], axis=2).reshape(-1, 2, 3)
    ends = np.concatenate([pair, star]).reshape(-1, 3)
    return ends, np.arange(len(ends), dtype=np.int64).reshape(-1, 2)


def brainPart(surface):
    """(the brain's surface, its vertex indices): the whole surface, or its brain part when it has parts."""
    if surface.get("parts") is None:
        return surface, np.arange(len(surface["points"]))
    return piece(surface, PART_BRAIN)


def rasToIjk(points, ijkToRas):
    """(n, 3) RAS points as (n, 3) IJK coordinates of a grid (4 x 4 ijkToRas)."""
    inverse = np.linalg.inv(np.asarray(ijkToRas, dtype=np.float64))
    points = np.asarray(points, dtype=np.float64)
    return points @ inverse[:3, :3].T + inverse[:3, 3]


def project(array, ijkToRas, points, outwardNormals, mode="max", depthMm=DEPTH_MM, stepMm=STEP_MM, chunk=20000,
            mask=None):
    """Vertex values of a map (numpy array (k, j, i) on the grid ijkToRas): along each vertex's inward normal (the
    outward normals negated, unit length), the maximum (mode "max") or the value of the largest magnitude ("extreme",
    for signed score maps). Outside the grid the map is 0; NaN is taken as 0. mask (boolean, the brain, on the same
    grid): each ray stops where it first leaves the mask after entering it (the samples before it enters are kept;
    the first sample always counts)."""
    from scipy import ndimage
    array = np.nan_to_num(np.asarray(array, dtype=np.float32))
    if mask is not None:
        mask = np.asarray(mask, dtype=np.float32)
        if mask.shape != array.shape:
            raise ValueError(f"The mask {mask.shape} is not on the grid of the map {array.shape}.")
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(outwardNormals, dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    inward = -normals / lengths[:, None]
    distances = offsets(depthMm, stepMm)
    out = np.zeros(len(points), dtype=np.float32)
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        d = inward[start:start + chunk]
        samples = p[:, None, :] + distances[None, :, None] * d[:, None, :]         # (v, s, 3) RAS
        ijk = rasToIjk(samples.reshape(-1, 3), ijkToRas)
        coordinates = ijk[:, ::-1].T                                                 # (k, j, i) rows
        values = ndimage.map_coordinates(array, coordinates, order=1, mode="constant", cval=0.0)
        values = values.reshape(len(p), len(distances))
        if mask is not None:                                                        # stop where the ray leaves it
            inside = ndimage.map_coordinates(mask, coordinates, order=0, mode="constant", cval=0.0)
            inside = inside.reshape(len(p), len(distances)) > 0
            started = np.maximum.accumulate(inside, axis=1)
            valid = ~np.maximum.accumulate(started & ~inside, axis=1)
            valid[:, 0] = True
        if mode == "extreme":
            if mask is not None:
                values = np.where(valid, values, 0.0)
            index = np.argmax(np.abs(values), axis=1)
            out[start:start + chunk] = values[np.arange(len(p)), index]
        else:
            if mask is not None:
                values = np.where(valid, values, -np.inf)
            out[start:start + chunk] = values.max(axis=1)
    return out


def vertexLabels(labels, ijkToRas, points, outwardNormals, depthMm=DEPTH_MM, stepMm=STEP_MM, chunk=20000):
    """The region of each vertex (for the names at the mouse on the 3D-SSP): the first label (not 0) met along its
    inward normal, from the surface to depthMm (nearest voxel of labels, (k, j, i) on the grid ijkToRas); 0 when the
    ray meets none."""
    labels = np.asarray(labels)
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(outwardNormals, dtype=np.float64)
    lengths = np.linalg.norm(normals, axis=1)
    lengths[lengths == 0] = 1.0
    inward = -normals / lengths[:, None]
    distances = offsets(depthMm, stepMm)
    shape = np.array(labels.shape)
    out = np.zeros(len(points), dtype=np.int32)
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        d = inward[start:start + chunk]
        samples = p[:, None, :] + distances[None, :, None] * d[:, None, :]
        kji = np.floor(rasToIjk(samples.reshape(-1, 3), ijkToRas)[:, ::-1] + 0.5).astype(np.int64)
        inside = np.all((kji >= 0) & (kji < shape), axis=1)
        values = np.zeros(len(kji), dtype=np.int32)
        values[inside] = labels[kji[inside, 0], kji[inside, 1], kji[inside, 2]]
        values = values.reshape(len(p), len(distances))
        found = values > 0
        first = np.argmax(found, axis=1)
        out[start:start + chunk] = np.where(found.any(axis=1), values[np.arange(len(p)), first], 0)
    return out


def scores(patient, mean, sd, n=None, kind=nr.SCORE_Z, floorFraction=nr.SD_FLOOR_FRACTION):
    """Vertex z (or t) of the patient's projection against the normals' (negative: below the normals); the SD with
    the floor of the voxel scores (a fraction of its median)."""
    patient = np.asarray(patient, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    sd = nr.sdFloor(sd, np.ones(np.shape(sd), dtype=bool), floorFraction)
    factor = nr.tFactor(n) if kind == nr.SCORE_T else 1.0
    return ((patient - mean) / (sd * np.float32(factor))).astype(np.float32)


def signature(points, normals, depthMm, stepMm, extra=()):
    """Short hash of a surface (vertices, normals rounded to 0.01 mm) and the projection, the key of the cached
    projections."""
    digest = hashlib.sha1()
    digest.update(str(len(points)).encode())
    for values in (points, normals):
        digest.update(np.round(np.asarray(values, dtype=np.float64), 2).astype(np.float32).tobytes())
    digest.update(f"{depthMm:g}/{stepMm:g}".encode())
    for value in extra:
        digest.update(str(value).encode("utf-8"))
    return digest.hexdigest()[:16]


def write(path, surface, groups, meta):
    """The surface ({"points", "normals", "triangles"}) and the normals' vertex statistics ({group key: {"mean", "sd",
    "n", "name"} and, of the age regression, "slope" and "model"}) in an .npz; meta (depth, step, FWHM, map type, version, ...) as JSON inside."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    arrays = {"points": np.asarray(surface["points"], np.float32), "normals": np.asarray(surface["normals"], np.float32),
              "triangles": np.asarray(surface["triangles"], np.int32)}
    if surface.get("parts") is not None:
        arrays["parts"] = np.asarray(surface["parts"], np.int8)
    names = {}
    for key, group in groups.items():
        arrays[f"mean__{key}"] = np.asarray(group["mean"], np.float32)
        arrays[f"sd__{key}"] = np.asarray(group["sd"], np.float32)
        names[key] = {"name": group.get("name") or key, "n": int(group.get("n") or 0)}
        if group.get("slope") is not None:      # the age regression: mean = intercept at the mean age, sd = residual
            arrays[f"slope__{key}"] = np.asarray(group["slope"], np.float32)
            names[key]["model"] = group.get("model") or {}
    arrays["meta"] = np.frombuffer(json.dumps(dict(meta, groups=names)).encode("utf-8"), dtype=np.uint8)
    temporary = path + ".tmp.npz"
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def read(path):
    """(surface, groups, meta) of write(); None when the file is missing or not readable."""
    try:
        with np.load(path) as data:
            meta = json.loads(bytes(data["meta"]).decode("utf-8"))
            surface = {"points": data["points"].astype(np.float64), "normals": data["normals"].astype(np.float64),
                       "triangles": data["triangles"].astype(np.int64)}
            if "parts" in data.files:
                surface["parts"] = data["parts"].astype(np.int8)
            groups = {}
            for key, info in (meta.get("groups") or {}).items():
                groups[key] = {"mean": data[f"mean__{key}"], "sd": data[f"sd__{key}"], "n": info.get("n"),
                               "name": info.get("name")}
                if f"slope__{key}" in data.files:
                    groups[key].update(slope=data[f"slope__{key}"], model=info.get("model") or {})
        return surface, groups, meta
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile, zlib.error):
        return None             # missing, cut short or damaged: made again by the caller where it can


def sspPath(folder, header):
    """The normals' projections of a database (stats/ssp.npz), None when missing."""
    relative = ((header or {}).get("statistics") or {}).get("ssp")
    path = os.path.join(folder, relative) if relative else ""
    return path if path and os.path.isfile(path) else None


def cachePath(folder, key):
    return os.path.join(folder, nr.CACHE_DIR, f"ssp_{key}.npz")


def sameSurface(a, b, tolerance=0.05):
    """Whether two surfaces have the same vertices (within tolerance mm)."""
    pa, pb = np.asarray(a["points"]), np.asarray(b["points"])
    return pa.shape == pb.shape and bool(np.allclose(pa, pb, atol=tolerance))


def surfaceColors(table, count=256):
    """count x 4 RGBA of the patient's projected values: the color map, opaque (the window, low to high, is given
    with the values)."""
    table = np.asarray(table, dtype=float)
    index = np.clip(np.rint(np.linspace(0, len(table) - 1, count)).astype(int), 0, len(table) - 1)
    rgba = np.ones((count, 4))
    rgba[:, :3] = table[index]
    return rgba


def _frame(focal, position, viewUp):
    """(direction of projection, up, right) unit vectors of a camera."""
    direction = np.asarray(focal, np.float64) - np.asarray(position, np.float64)
    direction /= np.linalg.norm(direction) or 1.0
    up = np.asarray(viewUp, np.float64)
    up = up - np.dot(up, direction) * direction
    up /= np.linalg.norm(up) or 1.0
    return direction, up, np.cross(direction, up)


def panOffset(center, focal, position, viewUp):
    """(right, up) mm of a camera's focal point from the centre, on its screen: its pan."""
    _, up, right = _frame(focal, position, viewUp)
    offset = np.asarray(focal, np.float64) - np.asarray(center, np.float64)
    return float(np.dot(offset, right)), float(np.dot(offset, up))


def pannedCamera(center, pan, focal, position, viewUp):
    """(focal point, position) of a camera moved to the screen pan (right, up) of another view, its own direction,
    up and distance kept (the views share zoom and pan, not rotation)."""
    direction, up, right = _frame(focal, position, viewUp)
    focal = np.asarray(focal, np.float64)
    distance = float(np.linalg.norm(focal - np.asarray(position, np.float64)))
    depth = float(np.dot(focal - np.asarray(center, np.float64), direction))
    newFocal = np.asarray(center, np.float64) + pan[0] * right + pan[1] * up + depth * direction
    return newFocal, newFocal - distance * direction

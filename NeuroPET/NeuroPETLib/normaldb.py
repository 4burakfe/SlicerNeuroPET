"""Neuro PET / SPECT normal databases on disk (no Slicer imports; numpy only): the folder layout, the header
(database.json), the subjects table (subjects.csv), age groups, the database list of a root folder, deletion,
predefined databases made from mean / SD maps, and the packaged (.zip) form of a predefined database.

A root folder (picked in the Neuro PET Database Manager) holds one folder per database, named after it:

    <root>/<database name>/
        database.json           header: name, mode (static / dynamic), kind (predefined / user defined), nuclide,
                                tracer, space, acquisition, segmentation, reference region, smoothing, age groups,
                                free text, statistics (subjects per group, mean / SD map files, when computed); a
                                dynamic database also its kinetic model ("kinetics": model, its maps, weighting,
                                time zero, t*, time window)
        reference_mask.nii.gz   copy of the reference region mask in the template space
        subjects.csv            user defined only: one row per subject (ID, age, scan date, added, map files)
        subjects/               user defined only: the maps of each subject (PET: SUV and SUVR, SPECT: counts and
                                ratio, so the reference region can be changed later)
        stats/                  mean and SD maps: master_mean / master_sd (all subjects) and <group>_mean /
                                <group>_sd for each age group

Predefined databases have no subject images: they hold only the mean / SD maps and the number of subjects that the
user gives. A user defined database starts empty; subjects are added from the Neuro workflows and its statistics are
computed from them. A user defined database can be exported as a predefined one (.zip, without subjects/).
"""

import csv
import datetime
import gzip
import io
import json
import os
import re
import shutil
import zipfile

import numpy as np

FORMAT_VERSION = 2      # 2: one folder per subject (subjects/<id>/: maps, native image, its info, transform)
HEADER_NAME = "database.json"
SUBJECTS_CSV = "subjects.csv"
SUBJECTS_DIR = "subjects"
STATS_DIR = "stats"
REFERENCE_MASK_NAME = "reference_mask.nii.gz"

STATIC, DYNAMIC = "static", "dynamic"
MODES = ((STATIC, "Static"), (DYNAMIC, "Dynamic"))
PREDEFINED, USER_DEFINED = "predefined", "user"
KINDS = ((PREDEFINED, "Predefined"), (USER_DEFINED, "User defined"))

# The template space and the region atlas of a database: ids of the atlas library (neuro.listSpaces /
# listSegmentations; a region atlas key is a segmentation and a grouping, neuro.regionAtlasKey)
SPACE = "MNI152NLin2009cSym"        # neuro.DEFAULT_SPACE
VOXEL_MM = 1.0

PET, SPECT = "PET", "SPECT"
MODALITIES = (PET, SPECT)
# What the maps hold: PET SUVR (SUV / reference) or SUV; SPECT counts / reference (ratio) or counts
MAP_SUVR, MAP_SUV, MAP_RATIO, MAP_COUNTS = "SUVR", "SUV", "Ratio", "Counts"
MAP_TYPES_BY_MODALITY = {PET: (MAP_SUVR, MAP_SUV), SPECT: (MAP_RATIO, MAP_COUNTS)}
MAP_TYPES = (MAP_SUVR, MAP_SUV, MAP_RATIO, MAP_COUNTS)

# Reference regions of the static normalization: the whole brain, a region of the database's own region atlas (sides
# merged; named in the header's "referenceStructure"), or a mask file of the user
REF_GLOBAL, REF_ATLAS, REF_CUSTOM = "global", "atlasRegion", "custom"
REFERENCE_REGIONS = (
    (REF_GLOBAL, "Global (whole brain)"),
    (REF_ATLAS, "Region of the region atlas"),
    (REF_CUSTOM, "Custom mask file"),
)
# reference regions of a new database picked in this order of preference among the atlas regions
PREFERRED_REFERENCES = ("Cerebellum Gray Matter", "Cerebellum Whole", "Pons")
DEFAULT_REFERENCE = REF_ATLAS
DEFAULT_REFERENCE_STRUCTURE = "Cerebellum Gray Matter"

# Nuclides of each modality with their brain tracers (the order of the lists). The tracer list of a nuclide starts
# with the nuclide itself (tracer not given); any other nuclide or tracer can be typed.
NUCLIDE_TRACERS = {
    PET: (
        ("F-18", ("FDG", "FDOPA", "Florbetapir", "Florbetaben", "Flutemetamol", "Flortaucipir", "MK-6240", "PI-2620",
                  "Fallypride", "FE-PE2I", "FET", "Flumazenil", "UCB-H", "FMISO")),
        ("C-11", ("PiB", "Raclopride", "UCB-J", "Flumazenil", "Methionine", "DASB", "PBR28", "PK11195")),
        ("O-15", ("Water",)),
        ("N-13", ("Ammonia",)),
        ("Ga-68", ("DOTATATE", "PSMA-11")),
        ("Cu-64", ()),
        ("Zr-89", ()),
    ),
    SPECT: (
        ("Tc-99m", ("HMPAO", "ECD", "TRODAT-1")),
        ("I-123", ("Ioflupane (DaTscan)", "IBZM", "Iomazenil")),
        ("Tl-201", ("Thallium chloride",)),
    ),
}


def nuclides(modality=PET):
    """Nuclides offered for a modality."""
    return [n for n, _ in NUCLIDE_TRACERS.get(modality, ())]


def tracers(nuclide, modality=None):
    """Tracers offered for a nuclide: the nuclide itself first (tracer not given), then its tracers (of the modality,
    else of any modality). A nuclide not in the lists offers only itself."""
    nuclide = str(nuclide or "").strip()
    if not nuclide:
        return []
    out = [nuclide]
    for mod in ([modality] if modality else MODALITIES):
        for name, names in NUCLIDE_TRACERS.get(mod, ()):
            if name.lower() == nuclide.lower():
                out.extend(t for t in names if t not in out)
    return out


def mapTypes(modality=PET):
    return MAP_TYPES_BY_MODALITY.get(modality, MAP_TYPES_BY_MODALITY[PET])

# Regions of the workflows (a region atlas key of the atlas library: neuro.regionAtlasKey, 'CerebrA:regions'); stored
# in the header so the subjects added and the patients compared use the same regions
DEFAULT_REGION_ATLAS = "CerebrA_PET:regions"   # neuro.DEFAULT_REGION_ATLAS (CerebrA PET, 0 mm growth)
REGION_GROUPINGS = ("regions", "broad", "compatible")       # neuro.GROUPINGS keys (sides separate)


def isRegionAtlas(key):
    """Whether key is a region atlas key of a database: '<segmentation>:<grouping>', sides separate."""
    segmentation, _, grouping = str(key or "").rpartition(":")
    return bool(segmentation) and grouping in REGION_GROUPINGS


MASTER = "master"
MASTER_TITLE = "Master (all subjects)"
IMAGE_EXTENSIONS = (".nii.gz", ".nii", ".nrrd", ".nhdr", ".mha", ".mhd")
SUBJECT_COLUMNS = ("id", "age", "sex", "scanDate", "added", "suvFile", "suvrFile", "referenceMean", "reference",
                   "normalization", "source", "nativeFile", "anatomy", "anatomyFile", "anatomyNativeFile",
                   # dynamic: {map name: file} (JSON), the regions' TAC fit values (JSON), their TACs (CSV)
                   "mapFiles", "fitsFile", "tacsFile",
                   # dynamic: the Data step's smoothing of the frames (FWHM mm, 0: none), the series file it came from
                   "seriesSmoothingMm", "sourceFile")
# How the subjects' maps are stored (shown in the Pipeline of a database; written into database.json)
STORAGE = {"grid": "MNI ICBM 152 2009c, 1 mm (the reference mask's grid)", "interpolation": "linear",
           "smoothing": "none (the database's FWHM is applied when the mean / SD are computed, and to the patient)",
           "native": "the image as added (before the normalization), with its tags (subjects/<id>/<id>_native.*)",
           "anatomy": "the subject's CT / MR when it has one: as added (subjects/<id>/<id>_anat_native.*, the PET "
                      "lying on it) and normalized with the PET's transform (subjects/<id>/<id>_<contrast>.*)"}

# Normalization of the subjects to the MNI space, stored categorically (the Neuro workflows offer it as the default and
# warn when a patient is normalized otherwise; "" / None: not specified, anything goes)
NORM_PET, NORM_ANATOMY, NORM_PET_TEMPLATE = "pet", "anatomy", "petTemplate"      # the Neuro modules' method keys
NORM_METHODS = (("", "Not specified"), (NORM_PET, "PET/SPECT to MR template"),
                (NORM_ANATOMY, "CT/MR to MR template, same transform to the PET/SPECT"),
                (NORM_PET_TEMPLATE, "PET/SPECT to PET template (the database's mean)"))
NORM_TEMPLATES = (("", "Not specified"), ("T1", "T1"), ("GM", "Grey matter probability"),
                  ("pseudoPET", "Synthetic PET (GM + 0.3 WM)"),
                  ("pseudoPETDopa", "Synthetic dopaminergic PET (striatum)"), ("T2", "T2"), ("PD", "PD"),
                  ("ctTemplate", "CT template (CT to CT)"))
# The subjects' CT / MR (anatomy): optional, any of these contrasts; their means are kept with the statistics and,
# with an iterative template, as templates of the database ("From DB" volumes: template keys "db:<volume>")
ANATOMY_CONTRASTS = ("CT", "T1", "T2", "PD")
DB_TEMPLATE_PREFIX = "db:"
DB_PET = DB_TEMPLATE_PREFIX + "PET"         # the database's PET template (else its master mean): PET to PET
ANATOMY_REFERENCE_VALUE = 100.0             # an MR is scaled to this median (brain) before it is averaged
NORM_ENGINES = (("", "Not specified"), ("brainsfit", "BRAINSFit"), ("iterative", "Iterative multi-resolution"))
NORM_LINEAR = (("", "Not specified"), ("Rigid", "Rigid"), ("ScaleSkewVersor3D", "Rigid + scale + skew"),
               ("Affine", "Affine"))
NORM_KEYS = ("method", "template", "engine", "linear", "deformable", "brainMask")
# the methods of a dynamic database: its summed image is normalized (the frames follow with the same transform)
DYNAMIC_NORM_METHODS = (("", "Not specified"), (NORM_PET, "Summed PET to MR template"),
                        (NORM_ANATOMY, "CT/MR to MR template, same transform to the series"),
                        (NORM_PET_TEMPLATE, "Summed PET to PET template (the database's summed images)"))

# Dynamic databases: the subjects' parametric maps of a kinetic model (PET4D kinetics.parametricMaps: the same code
# makes the subjects' maps and the patient's). Reference tissue models only: an image derived plasma input does not
# compare between subjects. A database keeps every voxel map of its model (kinetics.VOXEL_MAPS); its primary map is
# the one compared first. The settings that change the maps (model, weighting, time zero, t*, window, reference)
# are fixed once a subject is in.
# SRTM2 (the reference's k2' fixed: given, or per subject the median of its regions' SRTM fits) is the default: SRTM
# drifts to BPnd at its bound where a target is close to a scaled copy of the reference (a white matter reference,
# coarse early frames)
KINETIC_MODELS = (("SRTM2", "SRTM2 (reference k2' fixed, basis functions)"),
                  ("SRTM", "SRTM (simplified reference tissue, basis functions)"),
                  ("LoganRef", "Logan plot (reference region)"),
                  ("SUVR", "SUVR (ratio in a late time window)"))
KINETIC_MAPS = {"SRTM2": ("BPnd", "R1", "k2"), "SRTM": ("BPnd", "R1", "k2"), "LoganRef": ("DVR", "BPnd"),
                "SUVR": ("SUVR",)}
PRIMARY_MAPS = {"SRTM2": "BPnd", "SRTM": "BPnd", "LoganRef": "BPnd", "SUVR": "SUVR"}
DEFAULT_KINETIC_MODEL = "SRTM2"
KINETIC_WEIGHTINGS = (("duration", "Frame duration"), ("uniform", "Uniform"),
                      ("counts", "Frame duration / activity"))         # kinetics.WEIGHTINGS
TIME_FIRST_FRAME, TIME_INJECTION = "first", "injection"                # DynamicPETModeling time zeros
KINETIC_TIME_ZEROS = ((TIME_FIRST_FRAME, "Start of the first frame"), (TIME_INJECTION, "Injection time"))
DEFAULT_TSTAR_MIN = 20.0                    # kinetics.DEFAULT_TSTAR_MIN
SUVR_WINDOW_MINUTES = 30.0                  # no window given: the last 30 min of the series (kinetics.defaultWindow)
DYNAMIC_ACQUISITION = {"startMinutes": 0.0, "durationMinutes": 60.0}
# fixed once a dynamic database has a subject: they change the subjects' maps (made from series not kept)
DYNAMIC_LOCKED_KEYS = ("kinetics", "referenceRegion", "referenceStructure", "referenceErosionMm")


def defaultKinetics(model=DEFAULT_KINETIC_MODEL):
    """The kinetic settings of a new dynamic database: all maps of the model, its primary map, frame duration
    weighting, time zero at the first frame, t* (Logan) and window (SUVR; None: the last 30 min) by default."""
    if model not in KINETIC_MAPS:
        raise ValueError(f"Unknown kinetic model {model!r}; one of {', '.join(KINETIC_MAPS)}")
    return {"model": model, "maps": list(KINETIC_MAPS[model]), "primaryMap": PRIMARY_MAPS[model],
            "weighting": KINETIC_WEIGHTINGS[0][0], "timeZero": TIME_FIRST_FRAME, "tStarMin": DEFAULT_TSTAR_MIN,
            "window": {"startMinutes": None, "endMinutes": None}, "k2ref": None, "clipNegative": True}


def kinetics(header):
    """The kinetic settings of a dynamic database header (the defaults filled in), None for a static one."""
    if (header or {}).get("mode") != DYNAMIC:
        return None
    given = dict(header.get("kinetics") or {})
    out = defaultKinetics(given.get("model") if given.get("model") in KINETIC_MAPS else DEFAULT_KINETIC_MODEL)
    out.update({k: v for k, v in given.items() if k in out})
    out["window"] = dict(defaultKinetics()["window"], **(out.get("window") or {}))
    return out


def kineticErrors(settings):
    """Errors (list of str) of the kinetic settings of a dynamic database."""
    errors = []
    settings = settings or {}
    model = settings.get("model")
    if model not in KINETIC_MAPS:
        return [f"Pick the kinetic model ({', '.join(KINETIC_MAPS)})"]
    maps = list(settings.get("maps") or [])
    if sorted(maps) != sorted(KINETIC_MAPS[model]):
        errors.append(f"A {model} database keeps all of its maps: {', '.join(KINETIC_MAPS[model])}")
    if settings.get("primaryMap") not in KINETIC_MAPS[model]:
        errors.append(f"The primary map of a {model} database is one of {', '.join(KINETIC_MAPS[model])}")
    if settings.get("weighting") not in dict(KINETIC_WEIGHTINGS):
        errors.append("Unknown frame weighting")
    if settings.get("timeZero") not in dict(KINETIC_TIME_ZEROS):
        errors.append("Unknown time zero")
    try:
        tStar = float(settings.get("tStarMin"))
    except (TypeError, ValueError):
        tStar = -1.0
    if model == "LoganRef" and tStar <= 0:
        errors.append("t* of the Logan plot must be above 0 min")
    k2ref = settings.get("k2ref")
    if k2ref not in (None, "") and headerNumber(k2ref, -1.0) <= 0:
        errors.append("k2' of the reference must be above 0 (or not given)")
    window = settings.get("window") or {}
    start, end = window.get("startMinutes"), window.get("endMinutes")
    if model == "SUVR" and (start is None) != (end is None):
        errors.append("Give both ends of the SUVR time window (or neither: the last 30 min)")
    elif model == "SUVR" and start is not None and not 0 <= headerNumber(start, -1.0) < headerNumber(end, -1.0):
        errors.append("The SUVR time window must start at or after 0 and end after it starts")
    return errors


def kineticOptions(settings):
    """Options of PET4D kinetics.parametricMaps / fit from a database's kinetic settings (weighting, tStar, k2ref,
    window (start, end) minutes or None, clipNegative)."""
    settings = kinetics({"mode": DYNAMIC, "kinetics": settings})
    window = settings["window"]
    return {"weighting": settings["weighting"], "tStar": float(settings["tStarMin"]),
            "k2ref": None if settings.get("k2ref") in (None, "") else float(settings["k2ref"]),
            "window": (None if window.get("startMinutes") is None or window.get("endMinutes") is None
                       else (float(window["startMinutes"]), float(window["endMinutes"]))),
            "clipNegative": bool(settings.get("clipNegative", True))}


def kineticsText(settings, short=False):
    """'SRTM: BPnd, R1, k2' (short) or one line of the kinetic settings of a dynamic database."""
    if not settings:
        return ""
    settings = kinetics({"mode": DYNAMIC, "kinetics": settings})
    model = settings["model"]
    maps = ", ".join(settings["maps"])
    if short:
        return f"{model}: {maps}"
    parts = [f"{dict(KINETIC_MODELS).get(model, model)}; maps {maps} (primary {settings['primaryMap']})",
             f"{dict(KINETIC_WEIGHTINGS).get(settings['weighting'], settings['weighting']).lower()} weighting",
             "time zero: " + dict(KINETIC_TIME_ZEROS).get(settings["timeZero"], settings["timeZero"]).lower()]
    if model == "LoganRef":
        parts.append(f"t* {float(settings['tStarMin']):g} min"
                     + (f", k2' {float(settings['k2ref']):g}/min" if settings.get("k2ref") not in (None, "") else ""))
    if model == "SRTM2":
        parts.append(f"k2' {float(settings['k2ref']):g}/min" if settings.get("k2ref") not in (None, "") else
                     "k2' automatic (median of the SRTM fits)")
    if model == "SUVR":
        window = settings["window"]
        parts.append(f"window {float(window['startMinutes']):g}-{float(window['endMinutes']):g} min"
                     if window.get("startMinutes") is not None and window.get("endMinutes") is not None
                     else f"window: the last {SUVR_WINDOW_MINUTES:g} min")
    return ", ".join(parts)


def normMethods(mode=STATIC):
    """The normalization methods (key, title) of a database mode."""
    return DYNAMIC_NORM_METHODS if mode == DYNAMIC else NORM_METHODS


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------
def safeName(text):
    """A folder / file name made from text: letters, digits, space, '-', '_', '.' and '+' kept, the rest '_'; no
    leading / trailing dots or spaces. Empty for an empty name."""
    name = re.sub(r"[^\w \-.+]", "_", str(text or "").strip(), flags=re.UNICODE)
    return name.strip(" .")


def imageExtension(path):
    """Extension of an image file (.nii.gz counts as one), lower case; '' when not an image extension."""
    lower = str(path).lower()
    for ext in IMAGE_EXTENSIONS:
        if lower.endswith(ext):
            return ext
    return ""


# Where grown regions may go (white matter: probability >= 0.5 in the MNI WM map)
GROW_NO_WM, GROW_WITH_WM, GROW_ONLY_WM = "noWhiteMatter", "withWhiteMatter", "onlyWhiteMatter"
GROW_INTO = ((GROW_NO_WM, "CSF and cortex edge (not white matter)"), (GROW_WITH_WM, "White matter too"),
             (GROW_ONLY_WM, "White matter only"))
GROW_INTO_TEXT = {GROW_NO_WM: "", GROW_WITH_WM: "into the white matter too", GROW_ONLY_WM: "into the white matter only"}


def growInto(header):
    """GROW_* of a header ("growInto"; older headers: the "growIntoWhiteMatter" flag)."""
    value = header.get("growInto")
    if value in GROW_INTO_TEXT:
        return value
    return GROW_WITH_WM if header.get("growIntoWhiteMatter") else GROW_NO_WM


def regionAtlasTitle(key):
    """'CerebrA PET, broad regions' of a region atlas key (the segmentation's name from the atlas library)."""
    if not key:
        return ""
    from . import neuro
    return neuro.regionAtlasTitle(key)


def referenceTitle(key, structure=None):
    """Title of a reference region: its key (and structure for REF_ATLAS), or a database header."""
    if isinstance(key, dict):
        key, structure = key.get("referenceRegion"), key.get("referenceStructure")
    if key == REF_ATLAS:
        return str(structure or "").strip() or "Region of the region atlas"
    return next((title for k, title in REFERENCE_REGIONS if k == key), key or "")


def referenceStructures(key, structure=None):
    """Names of the regions of a reference region (sides merged): the region of the atlas for REF_ATLAS; None for
    global / custom."""
    if key == REF_ATLAS:
        return (str(structure).strip(),) if structure else None
    return None


def now():
    return datetime.datetime.now().replace(microsecond=0).isoformat()


# ---------------------------------------------------------------------------
# Age groups
# ---------------------------------------------------------------------------
def groupKey(name):
    """File name key of an age group ('40-59' -> 'age_40-59')."""
    return "age_" + (safeName(name).replace(" ", "_") or "group")


def _age(value):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return float(value)


def subjectAge(value):
    """The age of a subject row in years, None when empty or not a number (e.g. '45Y'): such a subject counts in
    the master maps only, not in an age group or the age summary."""
    try:
        return _age(value)
    except (TypeError, ValueError):
        return None


def headerNumber(value, default=0.0):
    """A number of a header (e.g. smoothingFwhmMm), default when empty or not a number (a hand edited header)."""
    try:
        return float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def validateAgeGroups(groups):
    """Errors (list of str) of age groups [{"name", "min", "max"}]: ages in years, min and max inclusive, max None
    for an open upper end. Names must be unique and the ranges must not overlap."""
    errors = []
    if not groups:
        return ["Define at least one age group"]
    seen = set()
    ranges = []
    for index, group in enumerate(groups):
        name = str(group.get("name", "")).strip()
        label = name or f"group {index + 1}"
        if not name:
            errors.append(f"Age group {index + 1} has no name")
        elif groupKey(name).lower() in seen:
            errors.append(f"Age group name '{name}' is used twice")
        seen.add(groupKey(name).lower())
        try:
            low, high = _age(group.get("min")), _age(group.get("max"))
        except (TypeError, ValueError):
            errors.append(f"Age group '{label}': the ages are not numbers")
            continue
        low = 0.0 if low is None else low
        if low < 0 or (high is not None and high < low):
            errors.append(f"Age group '{label}': the age range is not valid")
            continue
        ranges.append((low, float("inf") if high is None else high, label))
    ranges.sort()
    for (_, high, a), (low, _, b) in zip(ranges, ranges[1:]):
        if low <= high:
            errors.append(f"Age groups '{a}' and '{b}' overlap")
    return errors


def ageGroupOf(age, groups):
    """Name of the age group an age falls in (min <= age <= max), or None."""
    if age is None:
        return None
    for group in groups or ():
        low, high = _age(group.get("min")), _age(group.get("max"))
        if (low is None or age >= low) and (high is None or age <= high):
            return group["name"]
    return None


def ageGroupText(group):
    low, high = _age(group.get("min")), _age(group.get("max"))
    if high is None:
        return f"{group['name']} ({low or 0:g}+)"
    return f"{group['name']} ({low or 0:g}-{high:g})"


def ageSummary(ages):
    """{"n", "mean", "sd", "min", "max"} of a list of ages (None ignored); no identifying data."""
    values = np.array([a for a in (subjectAge(v) for v in ages) if a is not None], dtype=float)
    if values.size == 0:
        return {"n": 0}
    return {"n": int(values.size), "mean": round(float(values.mean()), 1),
            "sd": round(float(values.std(ddof=1)), 1) if values.size > 1 else 0.0,
            "min": round(float(values.min()), 1), "max": round(float(values.max()), 1)}


# ---------------------------------------------------------------------------
# Normalization settings
# ---------------------------------------------------------------------------
def databaseTemplateKey(volume):
    """'db:CT' of a database volume ('PET', 'CT', 'T1', ...)."""
    return DB_TEMPLATE_PREFIX + str(volume)


def isDatabaseTemplate(key):
    return str(key or "").startswith(DB_TEMPLATE_PREFIX)


def databaseTemplateVolume(key):
    """'CT' of 'db:CT'; '' for a template of the space."""
    return str(key)[len(DB_TEMPLATE_PREFIX):] if isDatabaseTemplate(key) else ""


def templateTitle(key, databaseName=None):
    """Title of a normalization template key: a volume of the space (NORM_TEMPLATES) or of a database ('From DB:
    <name> - CT mean')."""
    if isDatabaseTemplate(key):
        volume = databaseTemplateVolume(key)
        what = "PET template" if volume == "PET" else f"{volume} mean"
        return f"From DB: {databaseName} - {what}" if databaseName else f"From DB: {what}"
    return dict(NORM_TEMPLATES).get(key, key)


def databaseTemplateKeys(volumes, method, contrast=None):
    """The database's volumes (databaseVolumes keys) a normalization method registers to: PET to PET its PET template;
    the PET to an MR template its MR means; a CT / MR (contrast, None: any) its mean of that contrast."""
    if method == NORM_PET_TEMPLATE:
        wanted = [DB_PET]
    elif method == NORM_ANATOMY:
        wanted = [databaseTemplateKey(c) for c in ANATOMY_CONTRASTS if contrast in (None, "", c)]
    else:
        wanted = [databaseTemplateKey(c) for c in ANATOMY_CONTRASTS if c != "CT"]
    return [k for k in wanted if k in (volumes or {})]


def emptyNormalization():
    return {"method": "", "template": "", "engine": "", "linear": "", "deformable": None, "brainMask": None}


def isSpecified(normalization):
    return any(v not in ("", None) for v in (normalization or {}).values())


def _yesNo(value, yes, no):
    return yes if value else no


def normalizationText(normalization):
    """One line of the specified normalization settings ('Not specified' when none)."""
    n = dict(emptyNormalization(), **(normalization or {}))
    parts = []
    if n["method"]:
        method = dict(NORM_METHODS).get(n["method"], n["method"])
        if n["method"] == NORM_PET and n["template"]:
            method += f" ({templateTitle(n['template'])})"
        parts.append(method)
    elif n["template"]:
        parts.append(f"template {templateTitle(n['template'])}")
    if n["engine"]:
        parts.append(dict(NORM_ENGINES).get(n["engine"], n["engine"]))
    if n["linear"]:
        parts.append(dict(NORM_LINEAR).get(n["linear"], n["linear"]))
    if n["deformable"] is not None:
        parts.append(_yesNo(n["deformable"], "then deformable", "no deformable"))
    if n["brainMask"] is not None:
        parts.append(_yesNo(n["brainMask"], "skull-stripped template", "whole template"))
    return ", ".join(parts) if parts else "Not specified"


class _TemplateTitles(dict):
    """templateTitle() as a mapping (.get) for normalizationDifferences."""

    def get(self, key, default=None):
        return templateTitle(key)


def normalizationDifferences(expected, used):
    """How used (the settings a patient was normalized with) differs from expected (a database's): ["engine
    BRAINSFit (database: Iterative multi-resolution)", ...], only for the settings the database specifies. The
    template counts only for the PET/SPECT to MR template method."""
    expected = dict(emptyNormalization(), **(expected or {}))
    used = dict(emptyNormalization(), **(used or {}))
    titles = {"method": dict(NORM_METHODS), "template": _TemplateTitles(), "engine": dict(NORM_ENGINES),
              "linear": dict(NORM_LINEAR)}
    out = []
    for key in NORM_KEYS:
        want, got = expected[key], used[key]
        if want in ("", None):
            continue
        if key == "template" and (expected["method"] or used["method"]) not in ("", NORM_PET):
            continue
        if want != got:
            if key in titles:
                text = (f"{key} {titles[key].get(got, got) if got not in ('', None) else 'not known'} (database: "
                        f"{titles[key].get(want, want)})")
            else:
                text = (f"{'deformable stage' if key == 'deformable' else 'skull-stripped template'} "
                        f"{'not known' if got is None else _yesNo(got, 'on', 'off')} (database: "
                        f"{_yesNo(want, 'on', 'off')})")
            out.append(text)
    return out


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
def newHeader(name, mode=STATIC, kind=USER_DEFINED, **fields):
    """Header of a new database with the defaults; fields override them (see the keys below)."""
    header = {
        "formatVersion": FORMAT_VERSION,
        "storage": dict(STORAGE),
        "version": 1,           # database version: +1 at every new computation of the statistics
        "name": str(name).strip(),
        "mode": mode,
        "kind": kind,
        "modality": PET,
        "created": now(),
        "modified": now(),
        "nuclide": "",
        "tracer": "",
        "space": SPACE,
        "voxelSizeMm": VOXEL_MM,
        "acquisition": dict(DYNAMIC_ACQUISITION) if mode == DYNAMIC else {"startMinutes": None,
                                                                          "durationMinutes": None},
        "referenceRegion": DEFAULT_REFERENCE,
        "referenceStructure": DEFAULT_REFERENCE_STRUCTURE,
        "referenceMask": "",
        "mapType": MAP_SUVR,
        "smoothingFwhmMm": 0.0,
        "referenceErosionMm": 0.0,
        "regionAtlas": DEFAULT_REGION_ATLAS,
        "regionGrowMm": 0.0,
        "growInto": GROW_NO_WM,
        "normalization": emptyNormalization(),
        "ageStratified": False,
        "ageGroups": [],
        "scanner": "",
        "description": "",
        "statistics": {"computed": None, "stale": False, "groups": {}},
        # a mean map frozen as the template of the PET to PET normalization: {"file", "made", "fromVersion", "n"}
        "normalizationTemplate": {},
        # dynamic: the kinetic model of the subjects' maps (defaultKinetics); static: None
        "kinetics": defaultKinetics() if mode == DYNAMIC else None,
        # dynamic: the Data step's Gaussian smoothing of the frames (FWHM mm, 0: none; None: not set yet, the first
        # subject sets it); not locked: a subject made otherwise is only warned about
        "seriesSmoothingFwhmMm": None,
    }
    for key, value in fields.items():
        if key not in header:
            raise KeyError(key)
        header[key] = value
    if mode == DYNAMIC:         # the primary map (the one compared first) is the database's map type
        header["kinetics"] = kinetics(header)
        header["mapType"] = header["kinetics"]["primaryMap"]
    elif "mapType" not in fields:
        header["mapType"] = mapTypes(header["modality"])[0]     # SUVR (PET) / Ratio (SPECT)
    return header


def validateHeader(header):
    """Errors (list of str) of a header before the database is made."""
    errors = []
    if not safeName(header.get("name")):
        errors.append("Give the database a name")
    if header.get("mode") not in dict(MODES):
        errors.append("Unknown mode")
    if header.get("kind") not in dict(KINDS):
        errors.append("Unknown database kind")
    dynamic = header.get("mode") == DYNAMIC
    if header.get("modality") not in MODALITIES:
        errors.append("Pick the modality (PET or SPECT)")
    elif dynamic:
        if header.get("modality") != PET:
            errors.append("A dynamic database is a PET database")
        errors.extend(kineticErrors(header.get("kinetics")))
        if not errors and header.get("mapType") not in KINETIC_MAPS[header["kinetics"]["model"]]:
            errors.append("The map type of a dynamic database is one of its model's maps")
    elif header.get("mapType") not in mapTypes(header.get("modality")):
        errors.append(f"The map type of a {header.get('modality')} database is "
                      + " or ".join(mapTypes(header.get("modality"))))
    if not str(header.get("tracer", "")).strip():
        errors.append("Give the tracer")
    if not str(header.get("nuclide", "")).strip():
        errors.append("Give the nuclide")
    if header.get("mode") == STATIC and header.get("referenceRegion") not in dict(REFERENCE_REGIONS):
        errors.append("Pick the reference region of the normalization")
    elif dynamic and header.get("referenceRegion") not in (REF_ATLAS, REF_CUSTOM):
        errors.append("Pick the reference region of the kinetic model (a region of the region atlas or a mask file)")
    elif header.get("referenceRegion") == REF_ATLAS and not str(header.get("referenceStructure") or "").strip():
        errors.append("Pick the region of the region atlas used as the reference")
    for key, title in (("startMinutes", "start"), ("durationMinutes", "duration")):
        value = (header.get("acquisition") or {}).get(key)
        if value is not None and float(value) < 0:
            errors.append(f"The acquisition {title} cannot be negative")
    if float(header.get("smoothingFwhmMm") or 0) < 0:
        errors.append("The smoothing cannot be negative")
    if header.get("seriesSmoothingFwhmMm") not in (None, "") and headerNumber(header["seriesSmoothingFwhmMm"], -1.0) < 0:
        errors.append("The series smoothing cannot be negative")
    if float(header.get("referenceErosionMm") or 0) < 0:
        errors.append("The reference erosion cannot be negative")
    if float(header.get("regionGrowMm") or 0) < 0:
        errors.append("The region growth cannot be negative")
    if not isRegionAtlas(header.get("regionAtlas")):
        errors.append("Unknown region atlas (a segmentation and its grouping, e.g. CerebrA:regions)")
    if not str(header.get("space") or "").strip():
        errors.append("Pick the template space")
    if header.get("growInto") is not None and header.get("growInto") not in GROW_INTO_TEXT:
        errors.append("Unknown region growth target (growInto)")
    if (header.get("normalization") or {}).get("method", "") not in dict(normMethods(header.get("mode"))):
        errors.append("Unknown normalization method")
    if header.get("ageStratified"):
        errors.extend(validateAgeGroups(header.get("ageGroups")))
    return errors


def headerPath(folder):
    return os.path.join(folder, HEADER_NAME)


def readHeader(folder):
    with open(headerPath(folder), encoding="utf-8") as f:
        header = json.load(f)
    if not isinstance(header, dict) or "name" not in header:
        raise ValueError(f"{headerPath(folder)} is not a database header")
    header["growInto"] = growInto(header)
    header.pop("growIntoWhiteMatter", None)
    defaults = newHeader(header.get("name", ""), header.get("mode", STATIC), header.get("kind", USER_DEFINED))
    for key, value in defaults.items():
        header.setdefault(key, value)
    header["normalization"] = dict(emptyNormalization(), **(header.get("normalization") or {}))
    if header.get("mode") == DYNAMIC:
        header["kinetics"] = kinetics(header)
    return header


def writeText(path, text):
    """Write a text file through a temporary file next to it, so a crash or an error never leaves half a file."""
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(temporary, path)


def writeHeader(folder, header, touch=True):
    """Write database.json (through a temporary file, so a crash never leaves half a header)."""
    if touch:
        header["modified"] = now()
    writeText(headerPath(folder), json.dumps(header, indent=2, ensure_ascii=False) + "\n")


def isDatabase(folder):
    return os.path.isfile(headerPath(folder))


# ---------------------------------------------------------------------------
# Subjects (user defined)
# ---------------------------------------------------------------------------
def readSubjects(folder):
    path = os.path.join(folder, SUBJECTS_CSV)
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [dict(row) for row in csv.DictReader(f)]


def writeSubjects(folder, subjects):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=SUBJECT_COLUMNS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for subject in subjects:
        writer.writerow({k: "" if subject.get(k) is None else subject.get(k) for k in SUBJECT_COLUMNS})
    writeText(os.path.join(folder, SUBJECTS_CSV), out.getvalue())


def subjectDir(subjectId):
    """The folder of a subject, relative to the database folder: subjects/<id>."""
    return f"{SUBJECTS_DIR}/{safeName(subjectId) or 'subject'}"


def subjectFileNames(subjectId, extension=".nii.gz"):
    """(SUV file, SUVR file) of a subject, relative to the database folder."""
    name = safeName(subjectId) or "subject"
    return f"{subjectDir(subjectId)}/{name}_SUV{extension}", f"{subjectDir(subjectId)}/{name}_SUVR{extension}"


def nativeFileName(subjectId, extension=".nii.gz"):
    """The subject's native image (as added, before the normalization), relative to the database folder."""
    return f"{subjectDir(subjectId)}/{safeName(subjectId) or 'subject'}_native{extension}"


def nativeInfoName(subjectId):
    """The tags of the native image (age, sex, scanner, source ...): a JSON next to it."""
    return f"{subjectDir(subjectId)}/{safeName(subjectId) or 'subject'}_native.json"


def transformName(subjectId):
    """The subject's normalization matrices (the last one, and the passes of an iterative template)."""
    return f"{subjectDir(subjectId)}/transform.json"


def anatomyFileName(subjectId, contrast, extension=".nii.gz"):
    """The subject's CT / MR normalized with the PET (on the database grid), relative to the database folder."""
    return f"{subjectDir(subjectId)}/{safeName(subjectId) or 'subject'}_{safeName(contrast) or 'anatomy'}{extension}"


def anatomyNativeFileName(subjectId, extension=".nii.gz"):
    """The subject's CT / MR as added (its native image lies on it), relative to the database folder."""
    return f"{subjectDir(subjectId)}/{safeName(subjectId) or 'subject'}_anat_native{extension}"


def anatomyInfoName(subjectId):
    """The tags of the native CT / MR (contrast, source, how the PET was put on it): a JSON next to it."""
    return f"{subjectDir(subjectId)}/{safeName(subjectId) or 'subject'}_anat_native.json"


def writeAnatomyInfo(folder, subjectId, info):
    path = os.path.join(folder, anatomyInfoName(subjectId))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writeText(path, json.dumps(info, indent=1, ensure_ascii=False))
    return path


def readAnatomyInfo(folder, subjectId):
    path = os.path.join(folder, anatomyInfoName(subjectId))
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _subjectFile(folder, subject, key):
    relative = (subject or {}).get(key)
    path = os.path.join(folder, relative) if relative else ""
    return path if path and os.path.isfile(path) else None


def anatomyPath(folder, subject):
    """Absolute path of a subject row's normalized CT / MR, None when it has none."""
    return _subjectFile(folder, subject, "anatomyFile")


def anatomyNativePath(folder, subject):
    """Absolute path of a subject row's native CT / MR, None when it has none."""
    return _subjectFile(folder, subject, "anatomyNativeFile")


def anatomyCounts(folder, subjects=None):
    """{contrast: subjects with a normalized CT / MR of it}."""
    counts = {}
    for subject in readSubjects(folder) if subjects is None else subjects:
        if subject.get("anatomy") and anatomyPath(folder, subject):
            counts[subject["anatomy"]] = counts.get(subject["anatomy"], 0) + 1
    return counts


def anatomyScale(array, contrast, mask=None):
    """A normalized CT / MR ready to be averaged: a CT as it is (Hounsfield units); an MR divided by its median in the
    brain (mask; without one, the voxels above the image's mean) times ANATOMY_REFERENCE_VALUE, as MR intensities
    differ between scanners."""
    array = np.nan_to_num(np.asarray(array, dtype=np.float32))
    if contrast == "CT":
        return array
    inside = (np.asarray(mask) > 0) if mask is not None and np.shape(mask) == array.shape else None
    if inside is None or not inside.any():
        inside = array > float(array.mean())
    values = array[inside]
    median = float(np.median(values)) if values.size else 0.0
    if median <= 0:
        return array
    return (array * (ANATOMY_REFERENCE_VALUE / median)).astype(np.float32)


def writeNativeInfo(folder, subjectId, info):
    path = os.path.join(folder, nativeInfoName(subjectId))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    writeText(path, json.dumps(info, indent=1, ensure_ascii=False))
    return path


def readNativeInfo(folder, subjectId):
    path = os.path.join(folder, nativeInfoName(subjectId))
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def nativePath(folder, subject):
    """Absolute path of a subject row's native image, None when it has none (or the file is missing)."""
    relative = (subject or {}).get("nativeFile")
    path = os.path.join(folder, relative) if relative else ""
    return path if path and os.path.isfile(path) else None


def nativeCount(folder):
    """(subjects with their native image, subjects)."""
    subjects = readSubjects(folder)
    return sum(1 for s in subjects if nativePath(folder, s)), len(subjects)


def migrateLayout(folder):
    """Move a database of format 1 (subjects/<id>_SUV.nii.gz, transforms/<id>.json) to the folder per subject
    (format 2: subjects/<id>/...), updating subjects.csv; nothing for other formats or predefined databases. Returns
    the number of files moved."""
    header = readHeader(folder)
    if int(header.get("formatVersion") or 1) >= FORMAT_VERSION:
        return 0
    moved = 0
    subjects = readSubjects(folder)
    for subject in subjects:
        subjectId = subject.get("id", "")
        targets = dict(zip(("suvFile", "suvrFile"), subjectFileNames(subjectId)))
        for key, target in targets.items():
            relative = subject.get(key)
            if not relative or relative == target:
                continue
            source = os.path.join(folder, relative)
            if os.path.isfile(source):
                extension = imageExtension(source) or ".nii.gz"
                target = target[:-len(".nii.gz")] + extension
                os.makedirs(os.path.dirname(os.path.join(folder, target)), exist_ok=True)
                os.replace(source, os.path.join(folder, target))
                subject[key] = target
                moved += 1
        oldTransform = os.path.join(folder, "transforms", f"{safeName(subjectId) or 'subject'}.json")
        if os.path.isfile(oldTransform):
            target = os.path.join(folder, transformName(subjectId))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            os.replace(oldTransform, target)
            moved += 1
    writeSubjects(folder, subjects)
    oldFolder = os.path.join(folder, "transforms")
    if os.path.isdir(oldFolder) and not os.listdir(oldFolder):
        os.rmdir(oldFolder)
    header["formatVersion"] = FORMAT_VERSION
    header["storage"] = dict(STORAGE)
    writeHeader(folder, header, touch=False)
    return moved


def hasSubject(folder, subjectId):
    wanted = str(subjectId).strip().lower()
    return any(str(s.get("id", "")).strip().lower() == wanted for s in readSubjects(folder))


def checkSubjectId(folder, subjectId, replace=False, subjects=None):
    """Before a subject's files are written: ValueError when the ID is empty, is already in the database (unless
    replace), or names the same folder as another subject's ID ('A/1' and 'A_1' both give subjects/A_1; letter case
    aside, as on Windows), which would mix the two subjects' files."""
    subjectId = str(subjectId or "").strip()
    if not subjectId:
        raise ValueError("The subject needs an ID.")
    subjects = readSubjects(folder) if subjects is None else subjects
    wanted, folderName = subjectId.lower(), (safeName(subjectId) or "subject").lower()
    for subject in subjects:
        other = str(subject.get("id", "")).strip()
        if other.lower() == wanted:
            if not replace:
                raise ValueError(f"Subject '{subjectId}' is already in the database.")
        elif (safeName(other) or "subject").lower() == folderName:
            raise ValueError(f"The ID '{subjectId}' gives the same folder as subject '{other}' "
                             f"({subjectDir(subjectId)}); pick another ID.")
    return subjectId


def addSubject(folder, subject, normalization=None, replace=False):
    """Add a subject row (SUBJECT_COLUMNS; its files already written into subjects/) to a user defined database:
    the statistics become out of date, and a database whose normalization is not specified takes the subject's.
    A subject ID already there: ValueError unless replace. Returns the header written."""
    header = readHeader(folder)
    if header.get("kind") != USER_DEFINED:
        raise ValueError("Subjects can be added to user defined databases only.")
    subjects = readSubjects(folder)
    subjectId = checkSubjectId(folder, subject.get("id", ""), replace, subjects)
    same = [i for i, s in enumerate(subjects) if str(s.get("id", "")).strip().lower() == subjectId.lower()]
    row = dict(subject, id=subjectId)
    row.setdefault("added", now())
    if same:
        subjects[same[0]] = row
    else:
        subjects.append(row)
    os.makedirs(os.path.join(folder, SUBJECTS_DIR), exist_ok=True)
    writeSubjects(folder, subjects)
    stats = header.setdefault("statistics", {"computed": None, "stale": False, "groups": {}})
    if stats.get("computed"):
        stats["stale"] = True
    if normalization and not isSpecified(header.get("normalization")):
        # only the settings' keys (a batch plan carries others, e.g. the template pass)
        header["normalization"] = dict(emptyNormalization(), **{k: v for k, v in normalization.items()
                                                                 if k in NORM_KEYS})
    if isDynamic(header) and seriesSmoothing(header) is None and str(row.get("seriesSmoothingMm") or "").strip():
        # the first subject with a known Data step smoothing sets the database's
        header["seriesSmoothingFwhmMm"] = max(0.0, headerNumber(row["seriesSmoothingMm"], 0.0))
    writeHeader(folder, header)
    return header


def removeSubjects(folder, subjectIds):
    """Remove subjects (rows of subjects.csv and their files in subjects/) from a user defined database; computed
    statistics become out of date. Returns the IDs removed."""
    header = readHeader(folder)
    if header.get("kind") != USER_DEFINED:
        raise ValueError("Subjects can be removed from user defined databases only.")
    wanted = {str(i).strip().lower() for i in subjectIds}
    subjects = readSubjects(folder)
    keep, removed = [], []
    for subject in subjects:
        if str(subject.get("id", "")).strip().lower() in wanted:
            removed.append(subject)
        else:
            keep.append(subject)
    if not removed:
        return []
    subjectsRoot = os.path.realpath(os.path.join(folder, SUBJECTS_DIR))
    for subject in removed:
        for key in ("suvFile", "suvrFile", "nativeFile", "anatomyFile", "anatomyNativeFile"):
            relative = subject.get(key)
            path = os.path.realpath(os.path.join(folder, relative)) if relative else ""
            if path and path.startswith(subjectsRoot + os.sep) and os.path.isfile(path):
                os.remove(path)
        own = os.path.realpath(os.path.join(folder, subjectDir(subject.get("id", ""))))
        if own.startswith(subjectsRoot + os.sep) and os.path.isdir(own):
            shutil.rmtree(own)          # the subject's folder (native info, transform)
    writeSubjects(folder, keep)
    stats = header.setdefault("statistics", {"computed": None, "stale": False, "groups": {}})
    if stats.get("computed"):
        stats["stale"] = True
    writeHeader(folder, header)
    return [s.get("id") for s in removed]


BACKUP_DIR = ".backup"       # a subject's folder kept while it is added again (restoreSubjectFolder)


def backupSubjectFolder(folder, subjectId):
    """Before a subject is added (again): a copy of its folder (folder/.backup/<id>), so that a failure half way can
    put it back (restoreSubjectFolder). Returns {"existed": bool, "backup": path or None}."""
    own = os.path.join(folder, subjectDir(subjectId))
    state = {"existed": os.path.isdir(own), "backup": None}
    if state["existed"]:
        backup = os.path.join(folder, BACKUP_DIR, safeName(subjectId) or "subject")
        if os.path.isdir(backup):
            shutil.rmtree(backup)
        shutil.copytree(own, backup)
        state["backup"] = backup
    return state


def restoreSubjectFolder(folder, subjectId, state):
    """After a failed add: the subject's folder as it was (backupSubjectFolder), or no folder for a new subject (no
    files of a half added image left behind)."""
    own = os.path.join(folder, subjectDir(subjectId))
    if os.path.isdir(own):
        shutil.rmtree(own)
    if state and state.get("backup") and os.path.isdir(state["backup"]):
        shutil.move(state["backup"], own)
    dropSubjectBackup(folder, state)


def dropSubjectBackup(folder, state):
    """The backup of backupSubjectFolder removed (after the add or the restore)."""
    backup = (state or {}).get("backup")
    if backup and os.path.isdir(backup):
        shutil.rmtree(backup)
    root = os.path.join(folder, BACKUP_DIR)
    if os.path.isdir(root) and not os.listdir(root):
        os.rmdir(root)


ANATOMY_TABLE_COLUMNS = ("anatomy", "ct", "mr", "ct/mr")     # a subject table's column of the CT / MR file


def readSubjectTable(path):
    """{id lower case: {"id", "age", "sex", "anatomy"}} of a CSV / TSV with the subjects' age and sex (columns id /
    subject / participant_id, age, sex; comma, semicolon or tab separated) and optionally their CT / MR file (column
    anatomy, ct, mr or ct/mr; relative to the table's folder or absolute; "" when none); {} without a file."""
    if not path or not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        text = f.read()
    first = text.splitlines()[0] if text else ""
    delimiter = max(("\t", ";", ","), key=first.count)
    table = {}
    for row in csv.DictReader(io.StringIO(text), delimiter=delimiter):
        row = {str(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        subjectId = row.get("id") or row.get("subject") or row.get("participant_id") or row.get("subject_id")
        if subjectId:
            anatomy = next((row[c] for c in ANATOMY_TABLE_COLUMNS if row.get(c)), "")
            if anatomy and not os.path.isabs(anatomy):
                anatomy = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), anatomy))
            table[subjectId.lower()] = {"id": subjectId, "age": row.get("age", ""), "sex": row.get("sex", ""),
                                        "anatomy": anatomy}
    return table


def matchSubject(stem, table):
    """The row of table (readSubjectTable) for an image file stem: the ID itself, 'sub-<ID>', or an ID the stem
    starts with (followed by '_' / '-' / '.'); None when none fits."""
    lower = str(stem or "").lower()
    for candidate in (lower, lower[4:] if lower.startswith("sub-") else "sub-" + lower):
        if candidate in table:
            return table[candidate]
    best = None
    for key, row in table.items():
        for prefix in (key, "sub-" + key):
            if lower.startswith(prefix) and len(lower) > len(prefix) and lower[len(prefix)] in "_-." \
                    and (best is None or len(key) > len(best[0])):
                best = (key, row)
    return best[1] if best else None


def subjectCount(folder, header):
    """Subjects of a database: the rows of subjects.csv (user defined), the number given for the master maps
    (predefined)."""
    if header.get("kind") == USER_DEFINED:
        return len(readSubjects(folder))
    master = ((header.get("statistics") or {}).get("groups") or {}).get(MASTER) or {}
    try:
        return int(master.get("n") or 0)
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# Databases of a root folder
# ---------------------------------------------------------------------------
DEFAULT_ROOT_PARTS = ("NeuroPET", "Databases")


def bundledRootFolder():
    """<NeuroPET module>/Resources/Databases when it holds at least one entry (databases shipped with the module, as in
    the Castor client installers), else None."""
    folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Resources", "Databases")
    try:
        return folder if os.path.isdir(folder) and os.listdir(folder) else None
    except OSError:
        return None


def defaultRootFolder(home=None):
    """The database folder used while none is picked: the databases bundled in the module (Resources/Databases) when
    there are any and no home is given, else ~/NeuroPET/Databases (in the home folder, so not in a synced Documents
    folder; the databases take about 250 MB each)."""
    if home is None:
        bundled = bundledRootFolder()
        if bundled:
            return bundled
    return os.path.join(home or os.path.expanduser("~"), *DEFAULT_ROOT_PARTS)


def databaseFolder(root, name):
    return os.path.join(root, safeName(name))


def listDatabases(root, mode=None):
    """([(folder, header)], [(folder, error)]) of the databases in root (sorted by name), only those of mode when
    given. A folder without database.json is not a database; one with a broken header is reported in the errors."""
    found, errors = [], []
    if not root or not os.path.isdir(root):
        return found, errors
    for entry in sorted(os.listdir(root), key=str.lower):
        folder = os.path.join(root, entry)
        if not os.path.isdir(folder) or not isDatabase(folder):
            continue
        try:
            header = readHeader(folder)
        except (OSError, ValueError) as e:
            errors.append((folder, str(e)))
            continue
        if mode is None or header.get("mode") == mode:
            found.append((folder, header))
    return found, errors


def createDatabase(root, header):
    """Make the folder of a new database in root (named after it) with its header; subjects.csv and subjects/ for
    a user defined one. Returns the folder. Raises ValueError for a header with errors or a name already used."""
    errors = validateHeader(header)
    if errors:
        raise ValueError("\n".join(errors))
    if not root or not os.path.isdir(root):
        raise ValueError("Pick the database folder first")
    folder = databaseFolder(root, header["name"])
    if os.path.exists(folder):
        raise ValueError(f"A database or folder named '{os.path.basename(folder)}' already exists in {root}")
    os.makedirs(os.path.join(folder, STATS_DIR))
    if header["kind"] == USER_DEFINED:
        os.makedirs(os.path.join(folder, SUBJECTS_DIR))
        writeSubjects(folder, [])
    writeHeader(folder, header)
    return folder


# Settings that can be edited after a database is made; those of a predefined database's maps stay as they are
EDITABLE_KEYS = ("name", "modality", "nuclide", "tracer", "acquisition", "referenceRegion",
                 "referenceStructure", "referenceErosionMm", "smoothingFwhmMm", "mapType", "regionAtlas", "regionGrowMm", "growInto",
                 "normalization", "ageStratified", "ageGroups", "scanner", "description", "kinetics",
                 "seriesSmoothingFwhmMm")
PREDEFINED_FIXED_KEYS = ("referenceRegion", "referenceStructure", "referenceErosionMm", "smoothingFwhmMm", "mapType", "ageStratified",
                         "ageGroups")
STATISTICS_KEYS = ("referenceRegion", "referenceStructure", "referenceErosionMm", "smoothingFwhmMm", "ageStratified", "ageGroups",
                   "kinetics")
# of a user defined database: the regional statistics and the 3D-SSP projections (made with the mean / SD maps) are
# those of its regions and map type
REGION_STATISTICS_KEYS = ("regionAtlas", "regionGrowMm", "growInto", "mapType")
# of a predefined database with its regions stored (stats/regions.json, regions.seg.nrrd): the regions are those
REGION_KEYS = ("regionAtlas", "regionGrowMm", "growInto")


def fixedKeys(header, subjects=0):
    """The settings of a database that cannot be edited: those of a predefined database's maps, and its region
    settings when its regional statistics or regions are stored (the Review uses those, whatever the header says);
    of a dynamic database, once it has subjects, the kinetic model and the reference region (their maps were made
    with them, from series that are not kept)."""
    if header.get("kind") != PREDEFINED:
        return DYNAMIC_LOCKED_KEYS if header.get("mode") == DYNAMIC and subjects else ()
    stats = header.get("statistics") or {}
    return PREDEFINED_FIXED_KEYS + (REGION_KEYS if stats.get("regions") or stats.get("regionsSegmentation") else ())


def editedHeader(old, new, subjects=0):
    """(header, changes) of a database whose settings are edited: the editable keys from new (not the fixed ones of a
    predefined database), the rest (kind, mode, statistics, reference mask, version, ...) kept. changes: {"name",
    "reference" (region or erosion: the mask and the subjects' SUVR maps are to be made again), "statistics" (the
    mean / SD maps out of date), "normalization", "keys" [changed keys]}. subjects: the number of subjects in it
    (a dynamic database's kinetic settings are fixed once it has one). Raises ValueError for a header with errors."""
    header = json.loads(json.dumps(old))
    fixed = fixedKeys(old, subjects)
    changed = []
    for key in EDITABLE_KEYS:
        if key in fixed or key not in new:
            continue
        if json.dumps(new[key], sort_keys=True) != json.dumps(old.get(key), sort_keys=True):
            header[key] = json.loads(json.dumps(new[key]))
            changed.append(key)
    header["name"] = str(header.get("name", "")).strip()
    if not header["ageStratified"]:
        header["ageGroups"] = []
    if header.get("mode") == DYNAMIC:
        header["kinetics"] = kinetics(header)
        if header["mapType"] != header["kinetics"]["primaryMap"]:
            header["mapType"] = header["kinetics"]["primaryMap"]
            changed.append("mapType")
    errors = validateHeader(header)
    if errors:
        raise ValueError("\n".join(errors))
    changes = {"name": "name" in changed and safeName(header["name"]) != safeName(old.get("name", "")),
               "reference": any(k in changed for k in ("referenceRegion", "referenceStructure", "referenceErosionMm"))
               or (header.get("referenceRegion") == REF_ATLAS and "regionAtlas" in changed
                   and old.get("kind") != PREDEFINED),
               "statistics": any(k in changed for k in STATISTICS_KEYS) or (
                   old.get("kind") != PREDEFINED and any(k in changed for k in REGION_STATISTICS_KEYS)),
               "normalization": "normalization" in changed, "keys": changed}
    stats = header.setdefault("statistics", {"computed": None, "stale": False, "groups": {}})
    if changes["statistics"] and stats.get("computed"):
        stats["stale"] = True
    return header, changes


def renameDatabase(folder, root, name):
    """Move a database folder to the folder of its new name in root. Returns the new folder."""
    target = databaseFolder(root, name)
    if os.path.normcase(os.path.realpath(target)) == os.path.normcase(os.path.realpath(folder)):
        return folder
    if os.path.exists(target):
        raise ValueError(f"A database or folder named '{os.path.basename(target)}' already exists in {root}")
    if not _inside(folder, root):
        raise ValueError(f"{folder} is not in the database folder {root}")
    os.rename(folder, target)
    return target


def _inside(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([path, root]) == root and path != root


def deleteDatabase(folder, root):
    """Delete a database folder from disk. Only a database (with database.json) directly inside root."""
    if not isDatabase(folder):
        raise ValueError(f"{folder} is not a database")
    if not _inside(folder, root) or os.path.dirname(os.path.realpath(folder)) != os.path.realpath(root):
        raise ValueError(f"{folder} is not in the database folder {root}")
    shutil.rmtree(folder)


def summary(folder, header):
    """Table row of a database: {"name", "kind", "modality", "mode", "model", "nuclide", "tracer", "subjects",
    "reference", "ageGroups", "created", "statistics", "version"}."""
    stats = header.get("statistics") or {}
    if header.get("kind") == PREDEFINED:
        state = "Predefined maps"
    elif not stats.get("computed"):
        state = "Not computed"
    elif stats.get("stale"):
        state = "Out of date"
    else:
        state = "Up to date"
    groups = header.get("ageGroups") or []
    return {
        "name": header.get("name", os.path.basename(folder)),
        "version": header.get("version", 1),
        "kind": dict(KINDS).get(header.get("kind"), header.get("kind", "")),
        "modality": header.get("modality", PET),
        "mode": dict(MODES).get(header.get("mode"), header.get("mode", "")),
        "model": kineticsText(header.get("kinetics"), short=True) if header.get("mode") == DYNAMIC else "",
        "nuclide": header.get("nuclide", ""),
        "tracer": header.get("tracer", ""),
        "subjects": subjectCount(folder, header),
        "reference": referenceTitle(header),
        "ageGroups": ", ".join(ageGroupText(g) for g in groups) if header.get("ageStratified") and groups else "No",
        "created": str(header.get("created", ""))[:10],
        "statistics": state,
    }


TEMPLATE_NAME = "template.nii.gz"


def subjectMapKey(header):
    """Column of subjects.csv whose maps the mean / SD are made of: the ratio maps (SUVR / Ratio) or the SUV /
    count maps, by the database's map type. A dynamic database: 'map_<name>' of its map compared (a mapHeader's) or
    its primary map (subjectMapFile reads it)."""
    if isDynamic(header):
        return MAP_KEY_PREFIX + (header.get("compareMap") or kinetics(header)["primaryMap"])
    return "suvrFile" if header.get("mapType") in (MAP_SUVR, MAP_RATIO) else "suvFile"


# ---------------------------------------------------------------------------
# Dynamic databases: the parametric maps of each subject and their statistics
# ---------------------------------------------------------------------------
MAP_KEY_PREFIX = "map_"
# the regional value of a dynamic database: its regions' TACs fitted with the model, or the mean of the voxel map
REGION_TAC_FIT, REGION_VOXEL_MEAN = "tac", "voxel"
REGION_VALUE_KINDS = (REGION_TAC_FIT, REGION_VOXEL_MEAN)


def isDynamic(header):
    return (header or {}).get("mode") == DYNAMIC


def isRatioMap(header):
    """Whether the patient's image is divided by its reference region before the comparison: the ratio maps (SUVR /
    Ratio) of a static database (a dynamic database's maps are relative to the reference already)."""
    return (header or {}).get("mapType") in (MAP_SUVR, MAP_RATIO) and not isDynamic(header)


def seriesSmoothing(header):
    """The Data step's smoothing of a dynamic database's series (Gaussian FWHM mm of the frames before the motion
    correction; 0: none), None when it is not set yet."""
    value = (header or {}).get("seriesSmoothingFwhmMm")
    if value in (None, ""):
        return None
    number = headerNumber(value, -1.0)
    return number if number >= 0 else None


def seriesSmoothingText(value):
    """'5 mm FWHM', 'none' or 'not set' of a series smoothing (seriesSmoothing)."""
    if value is None:
        return "not set"
    return f"{float(value):g} mm FWHM" if float(value) > 0 else "none"


def sameSeriesSmoothing(a, b):
    """Whether two series smoothings (FWHM mm, None / 0: none) are the same."""
    return abs(float(a or 0.0) - float(b or 0.0)) < 1e-3


def seriesSmoothingWarning(header, fwhm):
    """A warning (str, '' when none) when a series smoothed with fwhm (mm; None / 0: not smoothed) is compared with
    or added to a dynamic database whose subjects' series were smoothed otherwise (the database's setting not set:
    nothing to say)."""
    expected = seriesSmoothing(header)
    if expected is None or sameSeriesSmoothing(expected, fwhm):
        return ""
    return (f"The series was smoothed {seriesSmoothingText(float(fwhm or 0.0))} on the Data step, the database's "
            f"subjects {seriesSmoothingText(expected)}: the maps are not made alike.")


def mapFileName(subjectId, mapName, extension=".nii.gz"):
    """A dynamic subject's parametric map (on the database grid), relative to the database folder."""
    return f"{subjectDir(subjectId)}/{safeName(subjectId) or 'subject'}_{safeName(mapName) or 'map'}{extension}"


def summedFileName(subjectId, extension=".nii.gz"):
    """A dynamic subject's summed image normalized (on the database grid): the PET to PET template's source."""
    return f"{subjectDir(subjectId)}/{safeName(subjectId) or 'subject'}_summed{extension}"


def fitsFileName(subjectId):
    """A dynamic subject's regional TAC fit values (JSON)."""
    return f"{subjectDir(subjectId)}/{safeName(subjectId) or 'subject'}_fits.json"


def regionsCsvName(subjectId):
    """A dynamic subject's region fits as CSV (the TACs beside it: <id>_regions_TACs.csv)."""
    return f"{subjectDir(subjectId)}/{safeName(subjectId) or 'subject'}_regions.csv"


def subjectMapFiles(subject):
    """{map name: relative file} of a dynamic subject (its mapFiles column)."""
    text = (subject or {}).get("mapFiles") or ""
    try:
        files = json.loads(text) if text else {}
    except ValueError:
        return {}
    return {str(k): str(v) for k, v in files.items() if v} if isinstance(files, dict) else {}


def subjectMapFile(subject, mapKey):
    """The relative file of a subject's map of subjectMapKey ('suvrFile', 'suvFile' or 'map_<name>'); '' if none."""
    if str(mapKey).startswith(MAP_KEY_PREFIX):
        return subjectMapFiles(subject).get(mapKey[len(MAP_KEY_PREFIX):], "")
    return (subject or {}).get(mapKey) or ""


def regionValuesKey(header):
    """The key of a database's regional values (regions.json 'maps', the cache): subjectMapKey, and for a dynamic
    database the kind of value (TAC fit or voxel map mean) too."""
    key = subjectMapKey(header)
    if isDynamic(header):
        key += "_" + (header.get("regionValues") or REGION_TAC_FIT)
    return key


def readFits(folder, subject):
    """{"model", "k2ref", "regions": {region: {map: value}}} of a dynamic subject's regional TAC fits; None without."""
    relative = (subject or {}).get("fitsFile") or ""
    path = os.path.join(folder, relative) if relative else ""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as stream:
            document = json.load(stream)
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def fitValues(document, mapName):
    """{region: value} of one map in a readFits document (regions without a finite value left out)."""
    out = {}
    for region, values in ((document or {}).get("regions") or {}).items():
        value = (values or {}).get(mapName)
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            out[region] = value
    return out


def mapStatsFileName(key, mapName, which, extension=".nii.gz"):
    """stats/ file of a group's map of a dynamic database: <key>_<map>_mean / _sd."""
    return f"{STATS_DIR}/{key}_{safeName(mapName) or 'map'}_{which}{extension}"


def mapRegionsFileName(mapName, how):
    """stats/ regional statistics of a dynamic database's map: regions_<map>_<tac|voxel>.json."""
    return f"{STATS_DIR}/regions_{safeName(mapName) or 'map'}_{how}.json"


def mapSspFileName(mapName):
    """stats/ normals' surface projections of a dynamic database's map: ssp_<map>.npz."""
    return f"{STATS_DIR}/ssp_{safeName(mapName) or 'map'}.npz"


def statisticsMaps(header):
    """The maps of a dynamic database with mean / SD maps (of the master group)."""
    master = ((header or {}).get("statistics") or {}).get("groups", {}).get(MASTER) or {}
    return [name for name, entry in (master.get("maps") or {}).items() if entry.get("mean") and entry.get("sd")]


def mapHeader(header, mapName, regionValues=REGION_TAC_FIT):
    """A dynamic database's header as one of its maps' (what the static review reads): the groups' mean / SD, the
    regional statistics (of the TAC fits or the voxel map means) and the surface projections of mapName; the map type
    the map's name (never divided by the reference again). Groups without that map are left out."""
    out = json.loads(json.dumps(header or {}))
    stats = out.setdefault("statistics", {})
    out["compareMap"] = mapName
    out["mapType"] = mapName
    out["regionValues"] = regionValues
    groups = {}
    for key, group in (stats.get("groups") or {}).items():
        entry = (group.get("maps") or {}).get(mapName) or {}
        if entry.get("mean") and entry.get("sd"):
            groups[key] = dict(group, mean=entry["mean"], sd=entry["sd"])
    stats["groups"] = groups
    perMap = (stats.get("mapStatistics") or {}).get(mapName) or {}
    stats["regions"] = (perMap.get("regions") or {}).get(regionValues)
    stats["ssp"] = perMap.get("ssp")
    return out


def statisticsGroups(header, subjects):
    """{key: {"name", "ids"}} of the mean / SD maps to make: the master (all subjects) and, when age stratified, each
    age group (subjects without an age go into the master only)."""
    groups = {MASTER: {"name": MASTER_TITLE, "ids": [s["id"] for s in subjects]}}
    if header.get("ageStratified"):
        for group in header.get("ageGroups") or []:
            groups[groupKey(group["name"])] = {"name": group["name"], "ids": []}
        for subject in subjects:
            name = ageGroupOf(subjectAge(subject.get("age")), header.get("ageGroups") or [])
            if name is not None:
                groups[groupKey(name)]["ids"].append(subject["id"])
    return groups


def resampledGrid(size, spacing, newSpacing):
    """The grid of an image resampled to an isotropic voxel size newSpacing (mm) over the same extent: (size per
    axis, shift of the first voxel's centre per axis in mm, along the image axes). size and spacing per axis (any
    order, the same for both)."""
    newSpacing = float(newSpacing)
    if newSpacing <= 0:
        raise ValueError("The voxel size must be above 0 mm")
    sizes, shifts = [], []
    for n, step in zip(size, spacing):
        extent = int(n) * float(step)
        sizes.append(max(1, int(round(extent / newSpacing))))
        shifts.append((newSpacing - float(step)) / 2.0)
    return tuple(sizes), tuple(shifts)


def gaussianSigmas(fwhmMm, spacing):
    """Gaussian sigma in voxels of each axis for a FWHM in mm (spacing of the same axes)."""
    return tuple(float(fwhmMm) / (2.0 * np.sqrt(2.0 * np.log(2.0))) / float(s) for s in spacing)


def smoothMap(array, fwhmMm, spacing):
    """Gaussian smoothing of a map (FWHM in mm; spacing in mm of the array's axes); NaN taken as 0."""
    array = np.nan_to_num(np.asarray(array, dtype=np.float32))
    if not fwhmMm or fwhmMm <= 0:
        return array
    from scipy import ndimage
    return ndimage.gaussian_filter(array, gaussianSigmas(fwhmMm, spacing), mode="constant").astype(np.float32)


class RunningStatistics:
    """Mean and SD (n - 1) of maps added one at a time, without keeping them all in memory."""

    def __init__(self):
        self.n = 0
        self.total = None
        self.squares = None

    def add(self, array):
        array = np.asarray(array, dtype=np.float64)
        if self.total is None:
            self.total, self.squares = np.zeros_like(array), np.zeros_like(array)
        elif array.shape != self.total.shape:
            raise ValueError(f"A map of shape {array.shape} does not fit the others {self.total.shape}.")
        self.total += array
        self.squares += array * array
        self.n += 1

    def mean(self):
        return (self.total / self.n).astype(np.float32)

    def sd(self):
        if self.n < 2:
            raise ValueError("The SD needs at least two subjects.")
        variance = (self.squares - self.total * self.total / self.n) / (self.n - 1)
        return np.sqrt(np.clip(variance, 0, None)).astype(np.float32)


def templatePath(folder, header):
    """The frozen normalization template of a database (normalizationTemplate), None when there is none."""
    relative = (header.get("normalizationTemplate") or {}).get("file")
    path = os.path.join(folder, relative) if relative else ""
    return path if path and os.path.isfile(path) else None


def _dropOldTemplate(folder, previous, relative):
    """After the header names the new template file: remove the previous one when it had another name (e.g. a
    template.nrrd replaced by a template.nii.gz)."""
    old = (previous or {}).get("file")
    if not old or old == relative or not old.startswith("template.") or "/" in old or "\\" in old:
        return          # only a template.<ext> of the database folder itself
    path = os.path.join(folder, old)
    try:
        if os.path.isfile(path):
            os.remove(path)
    except OSError:
        pass


def freezeTemplate(folder):
    """Copy the master mean map of a database as its normalization template (template.<ext>) and make PET to PET its
    normalization method: the subjects and the patients are then normalized to this fixed map, which does not
    change when the statistics are computed again (freeze again for the next iteration). Returns the header."""
    header = readHeader(folder)
    master = ((header.get("statistics") or {}).get("groups") or {}).get(MASTER) or {}
    source = os.path.join(folder, master["mean"]) if master.get("mean") else ""
    if not source or not os.path.isfile(source):
        raise ValueError("The database has no master mean map: compute the mean / SD maps first.")
    relative = "template" + (imageExtension(source) or ".nii.gz")
    shutil.copyfile(source, os.path.join(folder, relative))
    previous = header.get("normalizationTemplate") or {}
    header["normalizationTarget"] = normalizationTarget(header)
    header["normalizationTemplate"] = {"target": header["normalizationTarget"], "file": relative, "made": now(),
                                       "fromVersion": header.get("version", 1),
                                       "n": master.get("n"), "smoothingFwhmMm": header.get("smoothingFwhmMm"),
                                       "iteration": int(previous.get("iteration") or 0) + 1}
    means = ((header.get("statistics") or {}).get("anatomy") or {})
    anatomyTemplates = _copyAnatomyTemplates(folder, {c: {"file": os.path.join(folder, e["mean"]), "n": e.get("n")}
                                                      for c, e in means.items() if e.get("mean")}, previous)
    if anatomyTemplates:
        header["normalizationTemplate"]["anatomy"] = anatomyTemplates
    header["normalization"] = dict(emptyNormalization(), **(header.get("normalization") or {}))
    header["normalization"].update(method=NORM_PET_TEMPLATE, template="")
    writeHeader(folder, header)
    _dropOldTemplate(folder, previous, relative)
    return header


def normalizationTarget(header):
    """The MNI template key a database's subjects are registered to first (pass 0 of a template; the PET to MR
    template method's template): kept when the normalization becomes PET to PET; the synthetic PET when unknown."""
    norm = dict(emptyNormalization(), **(header.get("normalization") or {}))
    if norm.get("method") == NORM_PET and norm.get("template"):
        return norm["template"]
    return (header.get("normalizationTemplate") or {}).get("target") or header.get("normalizationTarget") \
        or "pseudoPET"


def pipelineRows(folder, header):
    """The details of how a database's maps are made, in the order of its steps: [(label, text), ...]."""
    rows = []
    if header.get("kind") == USER_DEFINED:
        storage = dict(STORAGE, **(header.get("storage") or {}))
        have, count = nativeCount(folder)
        rows.append(("Stored maps", f"{storage['grid']}, {storage['interpolation']} interpolation, smoothing "
                                    f"{storage['smoothing']}"))
        rows.append(("Native images", f"{have} of {count} subjects"
                     + ("" if have == count else " (add the others again, replacing them)")))
        counts = anatomyCounts(folder)
        rows.append(("CT / MR", ", ".join(f"{c}: {counts[c]}" for c in ANATOMY_CONTRASTS if c in counts)
                     + " of " + str(count) + " subjects" if counts else "none (optional)"))
    if isDynamic(header):
        rows.append(("Series smoothing (Data step)", seriesSmoothingText(seriesSmoothing(header))))
    target = normalizationTarget(header)
    rows.append(("Normalization target (pass 0)", templateTitle(target)))
    frozen = header.get("normalizationTemplate") or {}
    if frozen.get("file"):
        how = ("iterative build, " + f"{frozen.get('passes')} passes, "
               + ("converged" if frozen.get("converged") else "not converged")
               if frozen.get("built") == "iterative" else "mean map used as template")
        rows.append(("Normalization template", f"{frozen['file']} (n = {frozen.get('n')}, {how}, last pass "
                                               f"{frozen.get('iteration', 1)}, {str(frozen.get('made', ''))[:16]})"))
        for contrast, entry in (frozen.get("anatomy") or {}).items():
            rows.append((f"{contrast} template", f"{entry.get('file')} (n = {entry.get('n')}, mean of the subjects' "
                                                 f"{contrast} with the PET template's transforms)"))
    stats = header.get("statistics") or {}
    if header.get("kind") == USER_DEFINED:
        state = ("not computed" if not stats.get("computed") else
                 f"computed {str(stats.get('computed'))[:16]}" + (", out of date" if stats.get("stale") else ""))
        rows.append(("Mean / SD", f"{state}, smoothing {headerNumber(header.get('smoothingFwhmMm')):g} mm FWHM"))
    return rows


def _copyAnatomyTemplates(folder, sources, previous):
    """The mean CT / MR of each contrast ({contrast: {"file": path, "n": n}}) copied as template_<contrast>.<ext>;
    those of the previous template not made again are removed. Returns {contrast: {"file", "n"}}."""
    out = {}
    for contrast, entry in (sources or {}).items():
        source = (entry or {}).get("file")
        if not source or not os.path.isfile(source):
            continue
        relative = anatomyTemplateFileName(contrast, imageExtension(source) or ".nii.gz")
        target = os.path.join(folder, relative)
        if os.path.realpath(source) != os.path.realpath(target):
            shutil.copyfile(source, target)
        out[contrast] = {"file": relative, "n": entry.get("n")}
    for contrast, entry in ((previous or {}).get("anatomy") or {}).items():
        old = (entry or {}).get("file")
        if old and old != (out.get(contrast) or {}).get("file") and old.startswith("template_") and "/" not in old:
            try:
                os.remove(os.path.join(folder, old))
            except OSError:
                pass
    return out


def useTemplate(folder, source, n=None, iteration=None, anatomy=None, **details):
    """Copy an image (e.g. the last template of an iterative build) as the database's normalization template
    (template.<ext>) and make PET to PET its normalization method, as freezeTemplate(). anatomy: the mean CT / MR of
    each contrast made with it ({contrast: {"file": path, "n": n}}), kept as template_<contrast>.<ext>. Returns the
    header."""
    header = readHeader(folder)
    if not source or not os.path.isfile(source):
        raise ValueError(f"The template {source} does not exist.")
    relative = "template" + (imageExtension(source) or ".nii.gz")
    shutil.copyfile(source, os.path.join(folder, relative))
    previous = header.get("normalizationTemplate") or {}
    header["normalizationTarget"] = normalizationTarget(header)
    header["normalizationTemplate"] = dict({"file": relative, "made": now(), "fromVersion": header.get("version", 1),
                                            "n": n, "smoothingFwhmMm": header.get("smoothingFwhmMm"),
                                            "target": header["normalizationTarget"],
                                            "iteration": int(iteration if iteration is not None else
                                                             int(previous.get("iteration") or 0) + 1)}, **details)
    anatomyTemplates = _copyAnatomyTemplates(folder, anatomy, previous)
    if anatomyTemplates:
        header["normalizationTemplate"]["anatomy"] = anatomyTemplates
    header["normalization"] = dict(emptyNormalization(), **(header.get("normalization") or {}))
    header["normalization"].update(method=NORM_PET_TEMPLATE, template="")
    writeHeader(folder, header)
    _dropOldTemplate(folder, previous, relative)
    return header


def anatomyStatsFileName(contrast, extension=".nii.gz"):
    """stats/ file of the mean CT / MR of a contrast (all subjects that have one)."""
    return f"{STATS_DIR}/anatomy_{safeName(contrast)}_mean{extension}"


def anatomyTemplateFileName(contrast, extension=".nii.gz"):
    """The frozen CT / MR mean of a contrast that goes with the PET template (template_<contrast>.<ext>)."""
    return f"template_{safeName(contrast)}{extension}"


def databaseVolumes(folder, header):
    """{template key: path} of a database's own volumes in its space ("From DB"): 'db:PET' its PET template (else its
    master mean map), 'db:CT' / 'db:T1' / ... the mean CT / MR of each contrast (the frozen one of the template,
    else that of the statistics). Only files that exist."""
    out = {}
    if not folder or not header:
        return out
    pet = templatePath(folder, header)
    if not pet:
        master = ((header.get("statistics") or {}).get("groups") or {}).get(MASTER) or {}
        path = os.path.join(folder, master["mean"]) if master.get("mean") else ""
        pet = path if path and os.path.isfile(path) else None
    if pet:
        out[DB_PET] = pet
    frozen = (header.get("normalizationTemplate") or {}).get("anatomy") or {}
    stats = (header.get("statistics") or {}).get("anatomy") or {}
    for contrast in ANATOMY_CONTRASTS:
        for relative in ((frozen.get(contrast) or {}).get("file"), (stats.get(contrast) or {}).get("mean")):
            path = os.path.join(folder, relative) if relative else ""
            if path and os.path.isfile(path):
                out[databaseTemplateKey(contrast)] = path
                break
    return out


def statsFileName(key, which, extension=".nii.gz"):
    """stats/ file of a group: key MASTER or groupKey(name), which 'mean' or 'sd'."""
    return f"{STATS_DIR}/{key}_{which}{extension}"


# ---------------------------------------------------------------------------
# Predefined databases
# ---------------------------------------------------------------------------
def createPredefined(root, header, maps, maskPath=None):
    """Make a predefined database from mean / SD maps. maps: {MASTER or age group name: {"mean": path, "sd": path,
    "n": subjects}}; the master maps are required, and one entry per age group when the header is age stratified.
    The files are copied into stats/ (their format kept) and the mask, when given, as the reference mask. Returns
    the folder."""
    header = dict(header, kind=PREDEFINED)
    errors = validateHeader(header)
    groups = [MASTER] + ([g["name"] for g in header.get("ageGroups") or []] if header.get("ageStratified") else [])
    for name in groups:
        entry = maps.get(name) or {}
        title = MASTER_TITLE if name == MASTER else f"age group '{name}'"
        for which in ("mean", "sd"):
            path = entry.get(which)
            if not path or not os.path.isfile(path):
                errors.append(f"Pick the {which.upper() if which == 'sd' else which} map of the {title}")
            elif not imageExtension(path):
                errors.append(f"The {which} map of the {title} is not a NIfTI / NRRD / MetaImage file")
        try:
            if int(entry.get("n") or 0) < 1:
                errors.append(f"Give the number of subjects of the {title}")
        except (TypeError, ValueError):
            errors.append(f"The number of subjects of the {title} is not a whole number")
    if maskPath and not (os.path.isfile(maskPath) and imageExtension(maskPath)):
        errors.append("The reference mask is not an image file")
    if errors:
        raise ValueError("\n".join(errors))
    folder = createDatabase(root, header)
    try:
        statGroups = {}
        for name in groups:
            entry = maps[name]
            key = MASTER if name == MASTER else groupKey(name)
            files = {}
            for which in ("mean", "sd"):
                relative = statsFileName(key, which, imageExtension(entry[which]))
                shutil.copyfile(entry[which], os.path.join(folder, relative))
                files[which] = relative
            statGroups[key] = {"name": name, "n": int(entry["n"]), **files}
        if maskPath:
            relative = "reference_mask" + imageExtension(maskPath)
            shutil.copyfile(maskPath, os.path.join(folder, relative))
            header["referenceMask"] = relative
        header["statistics"] = {"computed": now(), "stale": False, "groups": statGroups}
        header["version"] = 1
        writeHeader(folder, header)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder


def imageShape(path):
    """(x, y, z) voxel counts of an image from its header alone (NIfTI .nii / .nii.gz, NRRD, MetaImage); None when
    the file is missing or its header is not understood."""
    lower = str(path).lower()
    try:
        if lower.endswith((".nii", ".nii.gz")):
            opener = gzip.open if lower.endswith(".gz") else open
            with opener(path, "rb") as f:
                raw = f.read(348)
            if len(raw) < 348:
                return None
            for order in ("<", ">"):
                if np.frombuffer(raw[:4], dtype=order + "i4")[0] == 348:
                    dims = np.frombuffer(raw[40:56], dtype=order + "i2")
                    return tuple(int(d) for d in dims[1:4]) if 3 <= dims[0] <= 7 else None
            return None
        if lower.endswith((".nrrd", ".mha", ".mhd")):
            with open(path, "rb") as f:
                text = f.read(1 << 20).split(b"\n\n", 1)[0].decode("latin-1")
            key = "sizes" if lower.endswith(".nrrd") else "DimSize"
            match = re.search(rf"^{key}\s*[:=]\s*(.+)$", text, re.MULTILINE)
            if not match:
                return None
            sizes = [int(v) for v in match.group(1).split()]
            if lower.endswith(".nrrd") and re.search(r"^kinds\s*:\s*(list|vector)", text, re.MULTILINE):
                sizes = sizes[1:]       # a segmentation with layers: the first axis is the layers
            return tuple(sizes[:3]) if len(sizes) >= 3 else None
    except (OSError, ValueError, EOFError):
        return None
    return None


def segmentNames(path):
    """Segment names of a Slicer segmentation file (.seg.nrrd header: SegmentN_Name), in order; None when the file
    cannot be read."""
    try:
        with open(path, "rb") as f:
            text = f.read(1 << 22).split(b"\n\n", 1)[0].decode("utf-8", "replace")
    except OSError:
        return None
    found = sorted((int(i), n.strip()) for i, n in re.findall(r"^Segment(\d+)_Name:=(.*)$", text, re.MULTILINE))
    return [n for _, n in found]


def exportCheck(folder, header=None):
    """(errors, warnings, contents) of a user defined database before it is exported as a predefined one. errors:
    what makes the package wrong (statistics missing or out of date, regional statistics or 3D-SSP projections of
    other settings or of an older version): compute the mean / SD maps again. warnings: what the package lacks (the
    Review then approximates). contents: lines on what goes in."""
    from . import ssp
    header = header or readHeader(folder)
    errors, warnings, contents = [], [], []
    if header.get("kind") != USER_DEFINED:
        return ["Only a user defined database can be exported as a predefined one"], warnings, contents
    stats = header.get("statistics") or {}
    if not stats.get("computed") or not stats.get("groups"):
        return ["Compute the mean and SD maps of the database first"], warnings, contents
    again = "compute the mean / SD maps again (Neuro PET Database Manager)"
    if stats.get("stale"):
        errors.append(f"The mean / SD maps are out of date (subjects or settings changed after they were computed): "
                      f"{again}.")
    count = subjectCount(folder, header)
    master = (stats["groups"].get(MASTER) or {}).get("n")
    if master is not None and count and int(master) != int(count):
        errors.append(f"The master mean / SD maps are of {master} subjects, the database has {count}: {again}.")
    mapKey = subjectMapKey(header)
    if stats.get("maps") and stats.get("maps") != mapKey:
        errors.append(f"The mean / SD maps were made from the {stats['maps'][:-4].upper()} maps, the database's map "
                      f"type is now {header.get('mapType')}: {again}.")
    fwhm = headerNumber(header.get("smoothingFwhmMm"))
    for key, group in stats["groups"].items():
        for which in ("mean", "sd"):
            relative = group.get(which)
            if not relative or not os.path.isfile(os.path.join(folder, relative)):
                errors.append(f"The {which} map of '{group.get('name') or key}' is missing: {again}.")
    # every map on the grid of the master mean (the Review compares them voxel by voxel)
    masterMean = (stats["groups"].get(MASTER) or {}).get("mean")
    grid = imageShape(os.path.join(folder, masterMean)) if masterMean else None
    if grid:
        others = [(f"the {w} map of '{g.get('name') or k}'", g.get(w)) for k, g in stats["groups"].items()
                  for w in ("mean", "sd")]
        others.append(("the reference mask", header.get("referenceMask")))
        for title, relative in others:
            shape = imageShape(os.path.join(folder, relative)) if relative else None
            if shape and shape != grid:
                errors.append(f"{title[0].upper() + title[1:]} is not on the grid of the master mean map "
                              f"({'x'.join(map(str, shape))} voxels, the mean {'x'.join(map(str, grid))}): {again}.")
    contents.append("Mean / SD maps: " + ", ".join(
        f"{MASTER_TITLE if k == MASTER else g.get('name') or k} (n = {g.get('n')})"
        for k, g in stats["groups"].items()))
    if header.get("referenceMask") and os.path.isfile(os.path.join(folder, header["referenceMask"])):
        contents.append(f"Reference mask: {referenceTitle(header)}")
    else:
        warnings.append("No reference mask copy: the reference region is taken from the user's atlas folder (not "
                        "possible for a custom or global reference).")
    for contrast, entry in (stats.get("anatomy") or {}).items():
        relative = entry.get("mean")
        if not relative or not os.path.isfile(os.path.join(folder, relative)):
            errors.append(f"The mean {contrast} map is missing: {again}.")
        elif grid and imageShape(os.path.join(folder, relative)) not in (None, grid):
            errors.append(f"The mean {contrast} map is not on the grid of the master mean map: {again}.")
        else:
            contents.append(f"Mean {contrast} (n = {entry.get('n')})")
    if templatePath(folder, header):
        contents.append("Normalization template (PET to PET)" + "".join(
            f", its {c} template" for c in ((header.get("normalizationTemplate") or {}).get("anatomy") or {})))
    elif (header.get("normalization") or {}).get("method") == NORM_PET_TEMPLATE:
        warnings.append("No frozen normalization template: the master mean map is used as the PET template.")
    # regional statistics
    relative = stats.get("regions")
    document = None
    if relative and os.path.isfile(os.path.join(folder, relative)):
        try:
            with open(os.path.join(folder, relative), encoding="utf-8") as stream:
                document = json.load(stream)
        except (OSError, ValueError):
            errors.append(f"{relative} cannot be read: {again}.")
    if document is None and not errors:
        warnings.append("No regional statistics (the atlas folder was not set when the mean / SD maps were "
                        "computed): the Review approximates the regional normal values from the voxel maps.")
    elif document is not None:
        settings = document.get("settings") or {}
        now_ = {"regionAtlas": header.get("regionAtlas") or DEFAULT_REGION_ATLAS,
                "growMm": float(header.get("regionGrowMm") or 0.0), "growInto": growInto(header),
                "referenceRegion": header.get("referenceRegion") or "",
                "erodeReferenceMm": float(header.get("referenceErosionMm") or 0.0), "mapType": header.get("mapType", "")}
        differing = [k for k, v in now_.items() if k in settings and (
            abs(float(settings[k]) - v) > 1e-6 if isinstance(v, float) else settings[k] != v)]
        if document.get("maps") != mapKey:
            differing.append("maps")
        if differing:
            errors.append("The regional statistics were made with other settings (" + ", ".join(differing)
                          + f"): {again}.")
        else:
            regionGroups = document.get("groups") or {}
            regions = (regionGroups.get(MASTER) or {}).get("regions") or {}
            lacking = [g.get("name") or k for k, g in stats["groups"].items()
                       if not (regionGroups.get(k) or {}).get("regions")]
            if lacking:
                # a user defined database makes them from its subjects; the package has none
                errors.append("The regional statistics have no values of " + ", ".join(f"'{n}'" for n in lacking)
                              + f": {again}.")
            contents.append(f"Regional statistics: {len(regions)} regions "
                            f"({regionAtlasTitle(now_['regionAtlas'])})")
    relative = stats.get("regionsSegmentation")
    sided = False
    if relative and os.path.isfile(os.path.join(folder, relative)):
        if document is not None and document.get("version") is not None and int(document["version"]) != int(
                header.get("version") or 1):
            errors.append(f"The stored regions are not those of the statistics: {again}.")
        else:
            allNames = segmentNames(os.path.join(folder, relative)) or []
            sided = {ssp.regionSide(n) for n in allNames} >= {"L", "R"}       # the Review's medial views
            names = [n for n in allNames if not n.lower().endswith("(reference)")
                     and "optic chiasm" not in n.lower()]
            if names and document is not None:
                known = {" ".join(k.lower().split())
                         for k in ((document.get("groups") or {}).get(MASTER) or {}).get("regions") or {}}
                unmatched = [n for n in names if " ".join(n.lower().split()) not in known]
                if len(unmatched) > len(names) // 10:
                    errors.append("The stored regions do not match the regional statistics (" + ", ".join(
                        unmatched[:5]) + (", ..." if len(unmatched) > 5 else "") + f"): {again}.")
            contents.append("Regions (segmentation; the user's atlas folder is not needed for them)")
    else:
        warnings.append("The regions themselves are not stored (made by an older version): they are drawn from the "
                        f"user's atlas folder, which must hold the same CerebrA files. To put them in, {again}.")
    # 3D-SSP projections of the normals
    relative = stats.get("ssp")
    read = ssp.read(os.path.join(folder, relative)) if relative else None
    if read is None:
        if relative:
            errors.append(f"{relative} is missing or cannot be read: {again}.")
        else:
            warnings.append("No 3D-SSP projections of the normals: the Review's 3D-SSP shows the voxel scores "
                            "projected, not the Minoshima scores.")
    else:
        surface, groups, meta = read
        problems = []
        if meta.get("maps") != mapKey:
            problems.append("another map type")
        if abs(float(meta.get("depthMm") or 0) - ssp.DEPTH_MM) > 1e-6 or not meta.get("clipToBrain"):
            problems.append("another projection depth")
        if int(meta.get("surface") or 0) < ssp.SURFACE_VERSION:
            problems.append("an older surface")
        if abs(float(meta.get("fwhmMm") or 0) - fwhm) > 1e-6:
            problems.append("another smoothing")
        if int(meta.get("version") or 0) != int(header.get("version") or 1):
            problems.append("another version of the statistics")
        missing = [k for k in stats["groups"] if k not in groups]
        if missing:
            problems.append("groups missing")
        if sided and not ssp.hasMedial(surface):
            problems.append("no medial surfaces for regions with sides")
        if problems:
            errors.append("The 3D-SSP projections are not those of the mean / SD maps (" + ", ".join(problems)
                          + f"): {again}.")
        else:
            contents.append(f"3D-SSP projections: {len(surface['points'])} vertices, "
                            + ("with" if ssp.hasMedial(surface) else "without") + " medial views")
    return errors, warnings, contents


def exportPredefined(folder, zipPath):
    """Write a user defined database as a predefined one: a .zip with database.json (kind predefined, the subjects
    reduced to an age summary), the reference mask and stats/; the subject maps stay out. Needs computed
    statistics that are up to date (exportCheck)."""
    header = readHeader(folder)
    errors = exportCheck(folder, header)[0]
    if errors:
        raise ValueError("\n".join(errors))
    stats = header.get("statistics") or {}
    subjects = readSubjects(folder)
    exported = dict(header, kind=PREDEFINED, exported=now(), exportedFrom=header.get("name"),
                    subjectAges=ageSummary(s.get("age") for s in subjects))
    exported["statistics"] = dict(stats, stale=False)
    base = safeName(header["name"])
    files = [header.get("referenceMask")] if header.get("referenceMask") else []
    if templatePath(folder, header):
        files.append(header["normalizationTemplate"]["file"])
        frozen = dict(header["normalizationTemplate"])
        kept = {c: e for c, e in (frozen.get("anatomy") or {}).items()
                if e.get("file") and os.path.isfile(os.path.join(folder, e["file"]))}
        files.extend(e["file"] for e in kept.values())
        if frozen.get("anatomy"):
            frozen["anatomy"] = kept
            exported["normalizationTemplate"] = frozen
    elif header.get("normalizationTemplate"):
        exported["normalizationTemplate"] = {}
    # the mean CT / MR of each contrast (a template for the CT / MR methods, a CT / MR atlas)
    means = {c: e for c, e in (stats.get("anatomy") or {}).items()
             if e.get("mean") and os.path.isfile(os.path.join(folder, e["mean"]))}
    files.extend(e["mean"] for e in means.values())
    if stats.get("anatomy"):
        exported["statistics"]["anatomy"] = means
    for group in stats["groups"].values():
        files.extend(group.get(w) for w in ("mean", "sd") if group.get(w))
    # the regional statistics, the 3D-SSP projections (Review) and the regions themselves, when made
    for key in ("regions", "ssp", "regionsSegmentation"):
        if stats.get(key):
            if os.path.isfile(os.path.join(folder, stats[key])):
                files.append(stats[key])
            else:
                exported["statistics"].pop(key, None)
    if "regionsSegmentation" not in exported["statistics"]:
        exported["statistics"].pop("regionsReference", None)
    with zipfile.ZipFile(zipPath, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{base}/{HEADER_NAME}", json.dumps(exported, indent=2, ensure_ascii=False) + "\n")
        for relative in files:
            path = os.path.join(folder, relative)
            if not os.path.isfile(path):
                raise ValueError(f"{relative} of the database is missing")
            archive.write(path, f"{base}/{relative}")
    # the package read back: every file its header names is in it (else the Review lacks it after the import)
    with zipfile.ZipFile(zipPath) as archive:
        packed = set(archive.namelist())
        bad = archive.testzip()
    lacking = [r for r in packageFiles(exported) if f"{base}/{r}" not in packed]
    if lacking or bad:
        os.remove(zipPath)
        raise ValueError("The package was not written completely (" + ", ".join(lacking or [bad]) + ")")
    return zipPath


def packageFiles(header):
    """The database files a header names (relative paths): reference mask, frozen template, mean / SD maps, regional
    statistics, 3D-SSP projections, stored regions."""
    stats = header.get("statistics") or {}
    files = [header.get("referenceMask"), (header.get("normalizationTemplate") or {}).get("file")]
    for group in (stats.get("groups") or {}).values():
        files.extend(group.get(w) for w in ("mean", "sd"))
    files.extend(stats.get(k) for k in ("regions", "ssp", "regionsSegmentation"))
    files.extend((e or {}).get("mean") for e in (stats.get("anatomy") or {}).values())
    files.extend((e or {}).get("file") for e in ((header.get("normalizationTemplate") or {}).get("anatomy")
                                                 or {}).values())
    return [f for f in files if f]


def _zipHeader(archive):
    """(prefix, header) of the database.json in a packaged database: at the top or in one top folder."""
    names = [n for n in archive.namelist() if n.rstrip("/").split("/")[-1] == HEADER_NAME]
    names = [n for n in names if n.count("/") <= 1]
    if len(names) != 1:
        raise ValueError("The file is not a packaged database (one database.json expected)")
    prefix = names[0][:-len(HEADER_NAME)]
    header = json.loads(archive.read(names[0]).decode("utf-8"))
    if not isinstance(header, dict) or "name" not in header:
        raise ValueError("The database.json of the package is not a database header")
    return prefix, header


def readPackage(zipPath):
    """Header of a packaged (.zip) database, without extracting it."""
    with zipfile.ZipFile(zipPath) as archive:
        return _zipHeader(archive)[1]


def importPackage(root, zipPath, name=None, origin=None):
    """Extract a packaged database into root as a predefined database (named name, else the name in its header).
    origin (where it was downloaded from, dbdownload.sourceInfo) is kept in its header ("source"). Paths that would leave the
    database folder are refused. Returns the folder."""
    if not root or not os.path.isdir(root):
        raise ValueError("Pick the database folder first")
    with zipfile.ZipFile(zipPath) as archive:
        prefix, header = _zipHeader(archive)
        header["kind"] = PREDEFINED
        if name:
            header["name"] = str(name).strip()
        folder = databaseFolder(root, header["name"])
        if not safeName(header["name"]):
            raise ValueError("The package has no database name")
        if os.path.exists(folder):
            raise ValueError(f"A database or folder named '{os.path.basename(folder)}' already exists in {root}")
        members = []
        for info in archive.infolist():
            if not info.filename.startswith(prefix) or info.is_dir():
                continue
            relative = info.filename[len(prefix):]
            if not relative or relative == HEADER_NAME:
                continue
            if relative.startswith(SUBJECTS_DIR + "/") or relative == SUBJECTS_CSV:
                continue        # a predefined database has no subjects
            target = os.path.join(folder, *relative.split("/"))
            if relative.startswith("/") or "\\" in relative or ".." in relative.split("/") or ":" in relative \
                    or not _inside(target, folder):
                raise ValueError(f"The package has an unsafe path: {info.filename}")
            members.append((info, target))
        os.makedirs(os.path.join(folder, STATS_DIR))
        try:
            for info, target in members:
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with archive.open(info) as source, open(target, "wb") as out:
                    shutil.copyfileobj(source, out)
            header.setdefault("imported", now())
            if origin:
                header["source"] = dict(origin)
            writeHeader(folder, header, touch=False)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
    return folder


def replacePredefined(root, zipPath, folder, origin=None):
    """Put a new version of a predefined database in place of folder (e.g. a package uploaded again with a new
    description): the old folder is moved aside, the package extracted, the old folder removed after; on an error
    the old one is put back. A user defined database is never replaced. Returns the new folder."""
    if not isDatabase(folder) or readHeader(folder).get("kind") != PREDEFINED:
        raise ValueError(f"{folder} is not a predefined database")
    if not _inside(folder, root) or os.path.dirname(os.path.realpath(folder)) != os.path.realpath(root):
        raise ValueError(f"{folder} is not in the database folder {root}")
    aside = folder + ".old"
    if os.path.exists(aside):
        shutil.rmtree(aside)
    os.replace(folder, aside)
    try:
        newFolder = importPackage(root, zipPath, None, origin)
    except Exception:
        if not os.path.exists(folder):
            os.replace(aside, folder)
        raise
    shutil.rmtree(aside, ignore_errors=True)
    return newFolder


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def meanAndSd(arrays):
    """Voxel-wise mean and SD (sample, ddof 1; 0 for one subject) of same-shape arrays, as float32."""
    stack = None
    count = 0
    total = None
    squares = None
    for array in arrays:
        values = np.asarray(array, dtype=np.float64)
        if total is None:
            total, squares = np.zeros_like(values), np.zeros_like(values)
            stack = values.shape
        elif values.shape != stack:
            raise ValueError(f"Map shapes differ: {values.shape} and {stack}")
        total += values
        squares += values * values
        count += 1
    if count == 0:
        raise ValueError("No maps")
    mean = total / count
    if count > 1:
        variance = np.maximum(squares - count * mean * mean, 0.0) / (count - 1)
    else:
        variance = np.zeros_like(mean)
    return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)

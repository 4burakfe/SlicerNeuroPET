"""FastSurfer MRI volume databases (Burak 2026-12-17): normal brain structure volumes from control T1 MRs.

A database of its own kind, next to the PET normal databases in the database folder but not one of them: a folder
holding MRI_HEADER_FILE (not database.json, so the PET database lists never see it), subjects.csv and per subject the
FastSurfer structure volumes (mL, measured on FastSurfer's conformed 1 mm grid before any cortex growth), the
FastSurfer labels and optionally the T1.

The head size: eTIV (estimated total intracranial volume, FreeSurfer's way): the T1 registered Rigid + Affine to the
template T1 of the space (MNI ICBM 2009c), eTIV = (the template's intracranial volume) / det(affine), the determinant
being how much the patient's head is enlarged to fit the template. The template's volume is its brain mask; being the
same constant for everybody it changes the mL, never the scores.

The model (Burak 2026-12-17: covariate, linear; men and women apart), for each structure:

    V = a + b (age - mean age) + c (eTIV - mean eTIV) + e,   residual SD s = sqrt(SSE / (n - 3))

A patient's score is the prediction-interval z (the PET age regression's, with eTIV added):

    z = (V - V_expected) / (s sqrt(1 + x0' (X'X)^-1 x0)),   x0 = (1, age - mean age, eTIV - mean eTIV)

and its percentile the t distribution's with n - 3 degrees of freedom. Computing the model also writes, for choosing
the model later, the residual SD of the age-only model and of the ratio (V / eTIV) model beside it
(stats/model_comparison.csv), and how far each dataset's subjects lie from the pooled model (stats/dataset_effects.csv).

numpy only (scipy used for the t distribution when it is there); the tests run without Slicer.
"""

import csv
import datetime
import json
import math
import os
import re

import numpy as np

MRI_HEADER_FILE = "mri_volume_database.json"
KIND = "fastsurferMri"
FORMAT_VERSION = 1
TITLE = "FastSurfer MRI"
SUBJECTS_FILE = "subjects.csv"
SUBJECTS_DIR = "subjects"
STATS_DIR = "stats"
MODEL_FILE = "volume_model.json"
MODEL_CSV = "volume_model.csv"
COMPARISON_CSV = "model_comparison.csv"
DATASET_CSV = "dataset_effects.csv"
SUBJECT_COLUMNS = ("id", "age", "sex", "dataset", "etivMl", "etivDet", "volumesFile", "labelsFile", "t1File",
                   "source", "weights", "added")
SEXES = (("M", "Men"), ("F", "Women"))
MIN_SUBJECTS = 10           # fewer subjects of a sex: no model for that sex
MODEL_COVARIATE = "age+etiv"
LINEAR_CHAIN = ("Rigid", "Affine")      # the eTIV registration's steps (normaldb.LINEAR_STEPS names)

# derived volumes (sums of the label-level structures), added to every subject's volumes
TOTAL_BRAIN = "Total brain"
TOTAL_VENTRICLES = "Total ventricles"
TOTAL_CORTEX = "Total cortical grey matter"
NOT_BRAIN_WORDS = ("ventricle", "csf", "choroid plexus")
VENTRICLE_WORDS = ("ventricle",)
CORTICAL = (
    "Caudal anterior cingulate", "Caudal middle frontal", "Cuneus", "Entorhinal", "Fusiform", "Inferior parietal",
    "Inferior temporal", "Isthmus cingulate", "Lateral occipital", "Lateral orbitofrontal", "Lingual",
    "Medial orbitofrontal", "Middle temporal", "Parahippocampal", "Paracentral", "Pars opercularis", "Pars orbitalis",
    "Pars triangularis", "Pericalcarine", "Postcentral", "Posterior cingulate", "Precentral", "Precuneus",
    "Rostral anterior cingulate", "Rostral middle frontal", "Superior frontal", "Superior parietal",
    "Superior temporal", "Supramarginal", "Transverse temporal", "Insula")
GROUP_NAMES = ("Cerebellum whole",)     # fastsurfer.REFERENCE_GROUPS: sums of others, not label-level


# --- the database folder ---------------------------------------------------------------------------------------------
def isMriDatabase(folder):
    return bool(folder) and os.path.isfile(os.path.join(folder, MRI_HEADER_FILE))


def readHeader(folder):
    """The header of an MRI volume database, None when the folder is not one."""
    path = os.path.join(folder or "", MRI_HEADER_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            header = json.load(f)
    except (OSError, ValueError):
        return None
    return header if isinstance(header, dict) and header.get("kind") == KIND else None


def writeHeader(folder, header):
    _writeJson(os.path.join(folder, MRI_HEADER_FILE), header)


def databases(root):
    """[(folder, header)] of the MRI volume databases in the database folder (one level down), by name."""
    out = []
    try:
        names = sorted(os.listdir(root or ""), key=str.lower)
    except OSError:
        return out
    for name in names:
        folder = os.path.join(root, name)
        header = readHeader(folder) if os.path.isdir(folder) else None
        if header is not None:
            out.append((folder, header))
    return out


def safeName(name):
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", str(name or "").strip()).strip(" .") or "MRI volumes"


def createDatabase(root, name, description="", space="", templateMl=None, templateMask=""):
    """A new empty MRI volume database folder under root; returns (folder, header)."""
    if not name or not str(name).strip():
        raise ValueError("Type the database name.")
    folder = os.path.join(root, safeName(name))
    if os.path.exists(folder):
        raise ValueError(f"'{folder}' is there already.")
    os.makedirs(os.path.join(folder, SUBJECTS_DIR))
    header = {"kind": KIND, "formatVersion": FORMAT_VERSION, "name": str(name).strip(), "description": description,
              "created": _now(), "regionMethod": "fastsurfer", "segmentation": "FastSurferVINN",
              "volumes": "FastSurfer structures on its conformed 1 mm grid, before any cortex growth",
              "etiv": {"space": space, "templateMl": None if templateMl is None else round(float(templateMl), 3),
                       "templateMask": os.path.basename(templateMask or ""), "linear": "+".join(LINEAR_CHAIN)},
              "model": MODEL_COVARIATE, "sexes": [s for s, _ in SEXES], "statistics": {}}
    writeHeader(folder, header)
    writeSubjects(folder, [])
    return folder, header


def subjectsPath(folder):
    return os.path.join(folder, SUBJECTS_FILE)


def readSubjects(folder):
    try:
        with open(subjectsPath(folder), newline="", encoding="utf-8") as f:
            return [dict(r) for r in csv.DictReader(f)]
    except OSError:
        return []


def writeSubjects(folder, rows):
    columns = list(SUBJECT_COLUMNS) + sorted({k for r in rows for k in r} - set(SUBJECT_COLUMNS))
    path = subjectsPath(folder)
    temporary = path + ".tmp"
    with open(temporary, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in columns})
    os.replace(temporary, path)


def subjectCount(folder):
    return len(readSubjects(folder))


def hasSubject(folder, subjectId):
    return any(r.get("id") == subjectId for r in readSubjects(folder))


def checkSubjectId(subjectId):
    subjectId = str(subjectId or "").strip()
    if not subjectId:
        raise ValueError("Type the subject ID.")
    if re.search(r"[\\/:*?\"<>|]", subjectId):
        raise ValueError("The subject ID cannot hold \\ / : * ? \" < > |")
    return subjectId


def subjectDir(subjectId):
    return f"{SUBJECTS_DIR}/{subjectId}"


def volumesFileName(subjectId):
    return f"{subjectDir(subjectId)}/{subjectId}_volumes.csv"


def labelsFileName(subjectId):
    return f"{subjectDir(subjectId)}/{subjectId}_fastsurfer_labels.nrrd"


def t1FileName(subjectId):
    return f"{subjectDir(subjectId)}/{subjectId}_T1.nii.gz"


def addSubject(folder, row, volumes, replace=False):
    """Write a subject's volumes CSV and its row in subjects.csv (row: SUBJECT_COLUMNS; volumesFile set here); the
    model is then out of date. Returns the row written."""
    subjectId = checkSubjectId(row.get("id"))
    rows = readSubjects(folder)
    if any(r.get("id") == subjectId for r in rows) and not replace:
        raise ValueError(f"Subject '{subjectId}' is already in the database.")
    sex = parseSex(row.get("sex"))
    if not sex:
        raise ValueError("The sex is not known: the volume databases keep men and women apart.")
    try:
        age = float(row.get("age"))
    except (TypeError, ValueError):
        raise ValueError("The age is not known: the model is an age regression.") from None
    if not volumes:
        raise ValueError("No structure volumes (make the FastSurfer regions first).")
    os.makedirs(os.path.join(folder, subjectDir(subjectId)), exist_ok=True)
    row = dict(row, id=subjectId, sex=sex, age=f"{age:g}", volumesFile=volumesFileName(subjectId),
               added=row.get("added") or _now())
    writeVolumes(os.path.join(folder, row["volumesFile"]), withDerived(volumes))
    rows = [r for r in rows if r.get("id") != subjectId] + [row]
    writeSubjects(folder, rows)
    markStale(folder)
    return row


def removeSubject(folder, subjectId):
    rows = readSubjects(folder)
    kept = [r for r in rows if r.get("id") != subjectId]
    if len(kept) != len(rows):
        writeSubjects(folder, kept)
        markStale(folder)
    return len(rows) - len(kept)


def markStale(folder):
    header = readHeader(folder)
    if header is None:
        return
    stats = header.get("statistics") or {}
    if stats.get("computed"):
        stats["stale"] = True
        header["statistics"] = stats
        writeHeader(folder, header)


def writeVolumes(path, volumes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Region", "Volume (mL)"])
        for name in sorted(volumes, key=str.lower):
            writer.writerow([name, f"{float(volumes[name]):.4f}"])


def readVolumes(path):
    out = {}
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    out[row["Region"]] = float(row["Volume (mL)"])
                except (KeyError, TypeError, ValueError):
                    continue
    except OSError:
        pass
    return out


# --- volumes ---------------------------------------------------------------------------------------------------------
def labelLevelNames(volumes):
    """The names of volumes that are one FastSurfer label each ('Putamen L', '3rd ventricle'), not the merged sides
    ('Putamen') nor the groups / derived totals."""
    names = set(volumes)
    out = []
    for name in names:
        if name.endswith((" L", " R")):
            out.append(name)
        elif (name + " L") not in names and (name + " R") not in names and name not in GROUP_NAMES \
                and name not in (TOTAL_BRAIN, TOTAL_VENTRICLES, TOTAL_CORTEX):
            out.append(name)
    return sorted(out)


def _base(name):
    return name[:-2] if name.endswith((" L", " R")) else name


def withDerived(volumes):
    """The volumes plus the totals: brain (every label but the ventricles, the CSF, the choroid plexus), ventricles
    (lateral, inferior lateral, 3rd, 4th) and cortical grey matter (the DKT parcels)."""
    out = {str(k): float(v) for k, v in (volumes or {}).items()}
    labels = labelLevelNames(out)
    if not labels:
        return out
    lower = {n: n.lower() for n in labels}
    out[TOTAL_BRAIN] = float(sum(out[n] for n in labels if not any(w in lower[n] for w in NOT_BRAIN_WORDS)))
    out[TOTAL_VENTRICLES] = float(sum(out[n] for n in labels if any(w in lower[n] for w in VENTRICLE_WORDS)))
    out[TOTAL_CORTEX] = float(sum(out[n] for n in labels if _base(n) in CORTICAL))
    return out


def maskVolumeMl(mask, ijkToRas):
    """mL of a mask (values > 0.5) on a grid."""
    unit = abs(float(np.linalg.det(np.asarray(ijkToRas, dtype=float)[:3, :3]))) / 1000.0
    return float(np.count_nonzero(np.asarray(mask) > 0.5)) * unit


def etivFromDet(det, templateMl):
    """eTIV (mL) of a head whose affine to the template has this determinant (moving to template: > 1 enlarged)."""
    det = float(det)
    if not det > 0:
        raise ValueError(f"The affine's determinant is {det:g}: no eTIV (a mirrored or failed registration).")
    return float(templateMl) / det


# --- sex and age -----------------------------------------------------------------------------------------------------
def parseSex(value):
    text = str(value or "").strip().lower()
    if text in ("m", "male", "man", "men", "e", "erkek"):
        return "M"
    if text in ("f", "female", "woman", "women", "k", "kadin", "kadın"):
        return "F"
    return ""


def sexTitle(sex):
    return dict(SEXES).get(parseSex(sex), "unknown")


# --- the model -------------------------------------------------------------------------------------------------------
def _fit(x, y):
    """(coefficients, residual SD, R2, (X'X)^-1) of y = X b (least squares), None when it cannot be fitted."""
    n, p = x.shape
    if n <= p:
        return None
    xtx = x.T @ x
    try:
        inverse = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return None
    coef = inverse @ (x.T @ y)
    residual = y - x @ coef
    sse = float(residual @ residual)
    sst = float(((y - y.mean()) ** 2).sum())
    sd = math.sqrt(sse / (n - p))
    return coef, sd, (1.0 - sse / sst) if sst > 0 else 0.0, inverse


def loadSubjectVolumes(folder, rows=None):
    """[(row, {name: mL})] of the subjects whose volumes file reads, age, sex and eTIV known."""
    out = []
    for row in rows if rows is not None else readSubjects(folder):
        volumes = readVolumes(os.path.join(folder, row.get("volumesFile") or ""))
        try:
            float(row.get("age"))
            float(row.get("etivMl"))
        except (TypeError, ValueError):
            continue
        if volumes and parseSex(row.get("sex")):
            out.append((row, volumes))
    return out


def computeModel(folder, minSubjects=MIN_SUBJECTS):
    """Fit the models of every structure for men and women apart, write stats/ (MODEL_FILE, MODEL_CSV,
    COMPARISON_CSV, DATASET_CSV) and the header's statistics. Returns the model dict."""
    header = readHeader(folder)
    if header is None:
        raise ValueError(f"'{folder}' is not a FastSurfer MRI volume database.")
    subjects = loadSubjectVolumes(folder)
    model = {"version": FORMAT_VERSION, "computed": _now(), "model": MODEL_COVARIATE, "n": len(subjects),
             "sexes": {}, "notes": []}
    comparison, datasets, table = [], [], []
    for sex, title in SEXES:
        group = [(r, v) for r, v in subjects if parseSex(r.get("sex")) == sex]
        if len(group) < minSubjects:
            model["notes"].append(f"{title}: {len(group)} subjects, fewer than {minSubjects}: no model.")
            continue
        age = np.array([float(r["age"]) for r, _ in group])
        icv = np.array([float(r["etivMl"]) for r, _ in group])
        names = sorted(set.intersection(*[set(v) for _, v in group]), key=str.lower)
        meanAge, meanIcv = float(age.mean()), float(icv.mean())
        x = np.column_stack([np.ones(len(group)), age - meanAge, icv - meanIcv])
        xAge = x[:, :2]
        fitted = _fit(x, np.zeros(len(group)) + 1.0)
        if fitted is None:
            model["notes"].append(f"{title}: the ages / eTIVs cannot be fitted (all alike?).")
            continue
        inverse = fitted[3]
        regions = {}
        labels = [str(r.get("dataset") or "") for r, _ in group]
        for name in names:
            y = np.array([v[name] for _, v in group], dtype=float)
            full = _fit(x, y)
            if full is None:
                continue
            coef, sd, r2, _ = full
            mean = float(y.mean())
            ageOnly = _fit(xAge, y)
            ratio = _fit(xAge, y / icv)
            regions[name] = {"coef": [float(c) for c in coef], "sd": sd, "r2": r2, "mean": mean}
            row = {"sex": sex, "region": name, "n": len(group), "meanMl": mean,
                   "covariateSdMl": sd, "covariateCvPct": 100.0 * sd / mean if mean else float("nan"),
                   "ageOnlySdMl": ageOnly[1] if ageOnly else float("nan"),
                   "ageOnlyCvPct": 100.0 * ageOnly[1] / mean if ageOnly and mean else float("nan"),
                   "ratioCvPct": 100.0 * ratio[1] / float((y / icv).mean()) if ratio and mean else float("nan"),
                   "covariateR2": r2, "ageOnlyR2": ageOnly[2] if ageOnly else float("nan")}
            comparison.append(row)
            table.append({"sex": sex, "region": name, "n": len(group), "intercept": coef[0],
                          "slopePer10yMl": 10.0 * coef[1], "slopePer10yPct": 1000.0 * coef[1] / mean if mean else 0.0,
                          "perEtivMl": coef[2], "residualSdMl": sd, "r2": r2})
            # each dataset's subjects against the pooled model: mean standardized residual
            residual = (y - x @ coef) / sd if sd > 0 else np.zeros_like(y)
            for label in sorted(set(labels)):
                pick = np.array([lab == label for lab in labels])
                count = int(pick.sum())
                meanZ = float(residual[pick].mean())
                datasets.append({"sex": sex, "region": name, "dataset": label or "(none)", "n": count,
                                 "meanZ": meanZ, "t": meanZ * math.sqrt(count)})
        model["sexes"][sex] = {"n": len(group), "meanAge": meanAge, "meanEtiv": meanIcv,
                               "ageRange": [float(age.min()), float(age.max())],
                               "etivRange": [float(icv.min()), float(icv.max())],
                               "xtxInverse": inverse.tolist(), "datasets": sorted(set(labels)), "regions": regions}
    stats = os.path.join(folder, STATS_DIR)
    os.makedirs(stats, exist_ok=True)
    _writeJson(os.path.join(stats, MODEL_FILE), model)
    _writeCsv(os.path.join(stats, MODEL_CSV), table)
    _writeCsv(os.path.join(stats, COMPARISON_CSV), comparison)
    _writeCsv(os.path.join(stats, DATASET_CSV), datasets)
    header["statistics"] = {"computed": model["computed"], "stale": False, "n": model["n"],
                            "sexes": {s: m["n"] for s, m in model["sexes"].items()}, "notes": model["notes"]}
    writeHeader(folder, header)
    return model


def readModel(folder):
    try:
        with open(os.path.join(folder, STATS_DIR, MODEL_FILE), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _tCdf(t, df):
    try:
        from scipy import stats
        return float(stats.t.cdf(t, df))
    except ImportError:
        return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))


def score(model, sex, name, volume, age, etiv):
    """{expected, sd (of the prediction), z, percentile, n} of a patient's structure volume, None when the model has
    no such sex / structure."""
    group = (model or {}).get("sexes", {}).get(parseSex(sex))
    if not group or name not in group["regions"]:
        return None
    region = group["regions"][name]
    x0 = np.array([1.0, float(age) - group["meanAge"], float(etiv) - group["meanEtiv"]])
    expected = float(x0 @ np.asarray(region["coef"]))
    leverage = float(x0 @ np.asarray(group["xtxInverse"]) @ x0)
    sd = region["sd"] * math.sqrt(1.0 + leverage)
    z = (float(volume) - expected) / sd if sd > 0 else float("nan")
    return {"expected": expected, "sd": sd, "z": z, "percentile": 100.0 * _tCdf(z, group["n"] - 3),
            "n": group["n"]}


def compareSubject(model, volumes, age, sex, etiv):
    """[{region, volume, expected, z, percentile}] of a patient (volumes {name: mL}, totals added) and the notes
    (age / eTIV outside the normals' range)."""
    sex = parseSex(sex)
    group = (model or {}).get("sexes", {}).get(sex)
    if group is None:
        return [], [f"The database has no model for {sexTitle(sex).lower() if sex else 'an unknown sex'}."]
    notes = []
    low, high = group["ageRange"]
    if not low <= float(age) <= high:
        notes.append(f"Age {float(age):g} is outside the normals' {low:g}-{high:g}: the expected volumes are "
                     "extrapolated.")
    low, high = group["etivRange"]
    if not low <= float(etiv) <= high:
        notes.append(f"eTIV {float(etiv):.0f} mL is outside the normals' {low:.0f}-{high:.0f} mL.")
    rows = []
    for name, value in sorted(withDerived(volumes).items(), key=lambda kv: kv[0].lower()):
        result = score(model, sex, name, value, age, etiv)
        if result is not None:
            rows.append(dict(result, region=name, volume=float(value)))
    return rows, notes


def comparisonCsv(rows):
    lines = ["Region,Volume (mL),Expected (mL),z,Percentile"]
    for r in rows:
        lines.append(f'"{r["region"]}",{r["volume"]:.3f},{r["expected"]:.3f},{r["z"]:.3f},{r["percentile"]:.2f}')
    return "\n".join(lines) + "\n"


# --- helpers ---------------------------------------------------------------------------------------------------------
def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _writeJson(path, value):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
    os.replace(temporary, path)


def _writeCsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        if not rows:
            f.write("")
            return
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})

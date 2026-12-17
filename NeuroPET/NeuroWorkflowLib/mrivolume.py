"""FastSurfer MRI volume database in the Neuro workflows (Burak 2026-12-17): the patient's FastSurfer structure volumes
compared with normal T1 MRs (z, percentile; men and women apart, age + eTIV linear model), and a patient added to such
a database. Shown in FastSurfer mode only, Static Review and Dynamic Review/Compare alike, under "Add to database".

The database itself: NeuroPETLib.mrivolumedb (numpy only). Here: the box, the eTIV (the T1 registered Rigid + Affine
to the space's template T1 once per T1, kept on the T1 node), the table and the add.
"""

import json
import logging
import os

import numpy as np
import qt
import slicer

from NeuroWorkflowLib.base import (FASTSURFER_LABELS_ROLE, METHOD_ANATOMY, NEURO_PREFIX, STEP_AFFINE, STEP_RIGID,
                                   _button, _ijkToRas, _vtkMatrix, iterativeChainSettings)
from NeuroPETLib import fastsurfer as fsr, mrivolumedb as mdb, neuro, normaldb

ETIV_ATTRIBUTE = NEURO_PREFIX + "MriEtiv"         # JSON {etivMl, det, templateMl, space} on the T1 node
SETTINGS_LAST_MRI_DB = "NeuroPET/MriVolumeDatabase/Last"
Z_WARN, Z_LOW = -1.65, -2.0                       # table colours (5th, ~2nd percentile)
ETIV_PLAUSIBLE_ML = (900.0, 2400.0)


class MriVolumeMixin:
    """The FastSurfer MRI volume database box of a Neuro workflow widget."""

    # --- the box -----------------------------------------------------------------------------------------------------
    def _buildMriVolumeBox(self, layout):
        box = qt.QGroupBox("FastSurfer MRI volume database")
        box.toolTip = ("FastSurfer regions only. The patient's structure volumes (FastSurfer, on its 1 mm grid, before "
                       "any cortex growth) against normal T1 MRs: expected volume from the patient's age and eTIV "
                       "(men and women apart), z and percentile. eTIV: the T1 registered Rigid + Affine to the "
                       "template T1; the template's brain mask volume divided by the affine's determinant.")
        form = qt.QFormLayout(box)
        row = qt.QHBoxLayout()
        self.mriDbCombo = qt.QComboBox()
        self.mriDbCombo.toolTip = "FastSurfer MRI volume databases of the database folder (None: volumes only)"
        row.addWidget(self.mriDbCombo, 1)
        self.mriNewButton = qt.QPushButton("New...")
        self.mriNewButton.toolTip = "Make a new, empty FastSurfer MRI volume database in the database folder"
        row.addWidget(self.mriNewButton)
        self.mriModelButton = qt.QPushButton("Compute model")
        self.mriModelButton.toolTip = ("Fit the model of every structure (men and women apart: volume = a + b age + "
                                       "c eTIV) and write stats/ (model, model comparison with age only and with the "
                                       "V/eTIV ratio, dataset effects)")
        row.addWidget(self.mriModelButton)
        form.addRow("Database:", row)
        self.mriInfoLabel = qt.QLabel()
        self.mriInfoLabel.wordWrap = True
        self.mriInfoLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        form.addRow(self.mriInfoLabel)
        self.mriEtivLabel = qt.QLabel()
        self.mriEtivLabel.wordWrap = True
        self.mriCompareButton = _button("Compare the volumes")
        self.mriCompareButton.toolTip = ("eTIV (once per T1: Rigid + Affine to the template T1), then each structure's "
                                         "z and percentile against the database's model. Done after Compare too "
                                         "when a database is picked.")
        form.addRow(self.mriEtivLabel)
        form.addRow(self.mriCompareButton)
        self.mriTable = qt.QTableWidget()
        self.mriTable.setColumnCount(5)
        self.mriTable.setHorizontalHeaderLabels(["Region", "Volume (mL)", "Expected (mL)", "z", "Percentile"])
        self.mriTable.horizontalHeader().setStretchLastSection(True)
        self.mriTable.verticalHeader().visible = False
        self.mriTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.mriTable.setMinimumHeight(220)
        self.mriTable.visible = False
        form.addRow(self.mriTable)
        self.mriCompareLabel = qt.QLabel()
        self.mriCompareLabel.wordWrap = True
        self.mriCompareLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        form.addRow(self.mriCompareLabel)
        # adding the patient
        self.mriSubjectEdit = qt.QLineEdit()
        self.mriSubjectEdit.toolTip = "ID of the subject in the MRI volume database"
        form.addRow("Subject ID:", self.mriSubjectEdit)
        self.mriDatasetEdit = qt.QLineEdit()
        self.mriDatasetEdit.toolTip = ("Label of the subject's source (dataset / centre / scanner, e.g. ds004856): kept "
                                       "in subjects.csv, the model's dataset effects are computed per label")
        form.addRow("Dataset:", self.mriDatasetEdit)
        self.mriStoreT1Check = qt.QCheckBox("Store the T1 too")
        self.mriStoreT1Check.checked = False
        self.mriStoreT1Check.toolTip = ("The T1 as it is (NIfTI, ~5-15 MB). Off: the FastSurfer labels (~1 MB) and "
                                        "the volumes only; FastSurfer can be run again from the source files.")
        form.addRow(self.mriStoreT1Check)
        self.mriAddButton = _button("Add to FastSurfer MRI DB")
        form.addRow(self.mriAddButton)
        self.mriAddLabel = qt.QLabel()
        self.mriAddLabel.wordWrap = True
        self.mriAddLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        form.addRow(self.mriAddLabel)
        layout.addWidget(box)
        self.mriBox = box
        box.visible = False
        self.mriDbCombo.connect("activated(int)", lambda i: self._onMriDatabasePicked())
        self.mriNewButton.connect("clicked()", self.onNewMriDatabase)
        self.mriModelButton.connect("clicked()", self.onComputeMriModel)
        self.mriCompareButton.connect("clicked()", lambda: self.onCompareMriVolumes())
        self.mriAddButton.connect("clicked()", self.onAddToMriDatabase)
        self._fillMriDatabases()

    def _mriDatabase(self):
        return self.mriDbCombo.currentData or "" if hasattr(self, "mriDbCombo") else ""

    def _fillMriDatabases(self):
        if not hasattr(self, "mriDbCombo"):
            return
        current = self.mriDbCombo.currentData if self.mriDbCombo.count else None
        if not current:
            current = str(qt.QSettings().value(SETTINGS_LAST_MRI_DB) or "")
        self.mriDbCombo.blockSignals(True)
        self.mriDbCombo.clear()
        self.mriDbCombo.addItem("None", "")
        for folder, header in mdb.databases(self.logic.databaseRoot()):
            stats = header.get("statistics") or {}
            self.mriDbCombo.addItem(f"{header.get('name')} (n = {mdb.subjectCount(folder)}"
                                    + ("" if stats.get("computed") and not stats.get("stale") else ", no model")
                                    + ")", folder)
        index = self.mriDbCombo.findData(current)
        self.mriDbCombo.setCurrentIndex(index if index >= 0 else 0)
        self.mriDbCombo.blockSignals(False)

    def _onMriDatabasePicked(self):
        qt.QSettings().setValue(SETTINGS_LAST_MRI_DB, self._mriDatabase())
        self._updateMriVolumeBox()

    def _updateMriVolumeBox(self):
        """Shown in FastSurfer mode only; the database line, the eTIV and the buttons."""
        if not hasattr(self, "mriBox"):
            return
        shown = bool(self.isFastSurfer())
        self.mriBox.visible = shown
        if not shown:
            return
        self._fillMriDatabases()
        folder = self._mriDatabase()
        header = mdb.readHeader(folder) if folder else None
        if header is None:
            self.mriInfoLabel.text = ("No MRI volume database picked: the volumes only (review table). 'New...' makes "
                                      "one in the database folder.")
        else:
            stats = header.get("statistics") or {}
            sexes = ", ".join(f"{mdb.sexTitle(s).lower()} {n}" for s, n in (stats.get("sexes") or {}).items())
            self.mriInfoLabel.text = (f"{header['name']}: {mdb.subjectCount(folder)} subjects. " + (
                f"Model of {stats['computed'][:10]} ({sexes or 'no sex with enough subjects'})"
                + (": subjects added since, compute it again." if stats.get("stale") else ".")
                if stats.get("computed") else "No model yet: Compute model."))
        t1 = self.anatomy()
        etiv = self._storedEtiv(t1)
        self.mriEtivLabel.text = ("eTIV: " + (f"{etiv['etivMl']:.0f} mL (affine determinant {etiv['det']:.3f})"
                                              if etiv else "not estimated yet (done at Compare)"))
        ready = t1 is not None and bool(self._mriVolumes())
        self.mriCompareButton.enabled = ready and header is not None and bool((header.get("statistics") or {})
                                                                              .get("computed"))
        self.mriAddButton.enabled = ready and header is not None
        self.mriModelButton.enabled = header is not None
        if not self.mriSubjectEdit.text and t1 is not None:
            self.mriSubjectEdit.text = self._suggestedMriSubjectId(t1)

    def _suggestedMriSubjectId(self, t1):
        try:
            from NeuroPETLib import staticneuro as sn
            source = t1.GetAttribute("DynamicPET.ImportedFrom") or t1.GetAttribute(NEURO_PREFIX + "ImportedFrom") or ""
            return sn.bidsSubjectId(source) if source else ""
        except Exception:       # noqa: BLE001 - only a suggestion
            return ""

    # --- volumes and eTIV --------------------------------------------------------------------------------------------
    def _mriVolumes(self):
        """{structure: mL} of the FastSurfer regions (before growth), else of the labels node; {} when neither."""
        volumes = self.logic.fastSurferVolumes(self.node("Segmentation"))
        if volumes:
            return volumes
        labels = self.node(FASTSURFER_LABELS_ROLE)
        if labels is None:
            return {}
        try:
            array = np.rint(slicer.util.arrayFromVolume(labels)).astype(np.int16)
            entries = fsr.regionEntries(fsr.segLogic().labelRows(), present=np.unique(array))
            return fsr.structureVolumes(array, _ijkToRas(labels), entries)
        except Exception:       # noqa: BLE001 - no DeepNeuroSeg: no volumes
            logging.warning("Neuro MRI DB: no volumes from the FastSurfer labels", exc_info=True)
            return {}

    @staticmethod
    def _storedEtiv(t1):
        if t1 is None:
            return None
        try:
            value = json.loads(t1.GetAttribute(ETIV_ATTRIBUTE) or "null")
        except ValueError:
            return None
        return value if isinstance(value, dict) and value.get("etivMl") else None

    def estimateEtiv(self, t1, again=False):
        """eTIV of the T1 (dict etivMl, det, templateMl, space): stored on the T1 node, else the T1 registered Rigid +
        Affine (iterative engine, centres of mass first, whole head, no SyN) to the space's template T1."""
        stored = None if again else self._storedEtiv(t1)
        if stored:
            return stored
        space = neuro.DEFAULT_SPACE
        files = neuro.atlasFiles(space)
        if neuro.DEFAULT_TEMPLATE not in files or neuro.BRAIN_MASK not in files:
            raise ValueError(f"The space {space} has no template T1 or no brain mask (atlas folder).")
        template = self.logic.loadAtlasVolume(files[neuro.DEFAULT_TEMPLATE], name=f"{space} T1")
        maskNode = self.logic.loadAtlasVolume(files[neuro.BRAIN_MASK], name=f"{space} brain mask")
        templateMl = mdb.maskVolumeMl(slicer.util.arrayFromVolume(maskNode), _ijkToRas(maskNode))
        settings = self.logic.defaultSettings(METHOD_ANATOMY)
        settings.update(iterativeChainSettings(normaldb.linearChainKey([STEP_RIGID, STEP_AFFINE]), False, False))
        settings.update(syn=False, initialization="useMomentsAlign", movingFunctional=False)
        result = self.logic.normalize(None, template, method=METHOD_ANATOMY, anatomy=t1, settings=settings, mask=None)
        if result.get("bspline") is not None and slicer.mrmlScene.IsNodePresent(result["bspline"]):
            slicer.mrmlScene.RemoveNode(result["bspline"])
        det = float(result["volumeChange"]["affine"]["det"])
        value = {"etivMl": mdb.etivFromDet(det, templateMl), "det": det, "templateMl": templateMl, "space": space,
                 "linear": "+".join(mdb.LINEAR_CHAIN)}
        t1.SetAttribute(ETIV_ATTRIBUTE, json.dumps(value))
        logging.info(f"Neuro MRI DB: eTIV of '{t1.GetName()}' {value['etivMl']:.0f} mL (det {det:.4f})")
        return value

    def _etivWithCursor(self, t1):
        if self._storedEtiv(t1):
            return self._storedEtiv(t1)
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        self.mriEtivLabel.text = "eTIV: registering the T1 to the template (Rigid + Affine)..."
        slicer.app.processEvents()
        try:
            return self.estimateEtiv(t1)
        finally:
            qt.QApplication.restoreOverrideCursor()

    @staticmethod
    def _etivNote(etiv):
        low, high = ETIV_PLAUSIBLE_ML
        if not low <= etiv["etivMl"] <= high:
            return (f"eTIV {etiv['etivMl']:.0f} mL is unusual ({low:.0f}-{high:.0f} expected): check the T1's "
                    "registration to the template.")
        return ""

    # --- compare -----------------------------------------------------------------------------------------------------
    def _autoMriVolumeCompare(self):
        """After Compare: the volumes compared too when FastSurfer regions and an MRI database with a model."""
        if not hasattr(self, "mriBox") or not self.isFastSurfer() or not self._mriDatabase():
            return
        header = mdb.readHeader(self._mriDatabase())
        if header is None or not (header.get("statistics") or {}).get("computed"):
            return
        self.onCompareMriVolumes(quiet=True)

    def onCompareMriVolumes(self, quiet=False):
        folder = self._mriDatabase()
        model = mdb.readModel(folder) if folder else None
        t1, volumes = self.anatomy(), self._mriVolumes()
        if model is None or t1 is None or not volumes:
            if not quiet:
                slicer.util.warningDisplay("Pick an MRI volume database with a model, and make the FastSurfer regions "
                                           "of the T1 first.", windowTitle="MRI volumes")
            return None
        age, sex = self._reviewAgeAndSex()
        if age is None or not mdb.parseSex(sex):
            self.mriCompareLabel.text = "The age and the sex are needed (Data step)."
            return None
        try:
            etiv = self._etivWithCursor(t1)
        except Exception as error:      # noqa: BLE001 - shown
            logging.exception("Neuro MRI DB: eTIV failed")
            self.mriCompareLabel.text = f"No eTIV: {error}"
            return None
        rows, notes = mdb.compareSubject(model, volumes, age, sex, etiv["etivMl"])
        note = self._etivNote(etiv)
        if note:
            notes.append(note)
        self._fillMriTable(rows)
        group = model["sexes"].get(mdb.parseSex(sex)) or {}
        low = sum(1 for r in rows if r["z"] <= Z_LOW)
        self.mriCompareLabel.text = " ".join(
            [f"Compared with {group.get('n', 0)} normal {mdb.sexTitle(sex).lower()} (age + eTIV model; patient age "
             f"{age:g}, eTIV {etiv['etivMl']:.0f} mL). {low} structure(s) at z <= {Z_LOW:g}."] + notes)
        self.mriResult = {"rows": rows, "notes": notes, "etiv": etiv, "folder": folder, "age": age, "sex": sex}
        self._updateMriVolumeBox()
        return self.mriResult

    def _fillMriTable(self, rows):
        table = self.mriTable
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        for index, r in enumerate(rows):
            cells = [r["region"], f"{r['volume']:.2f}", f"{r['expected']:.2f}", f"{r['z']:+.2f}",
                     f"{r['percentile']:.1f}"]
            for column, text in enumerate(cells):
                item = qt.QTableWidgetItem()
                if column:
                    item.setData(qt.Qt.DisplayRole, float(text))
                else:
                    item.setText(text)
                if column == 3 and r["z"] <= Z_WARN:
                    item.setBackground(qt.QColor("#f5b7b1" if r["z"] <= Z_LOW else "#fde2b8"))
                table.setItem(index, column, item)
        table.setSortingEnabled(True)
        table.resizeColumnsToContents()
        table.visible = bool(rows)

    # --- the database ------------------------------------------------------------------------------------------------
    def onNewMriDatabase(self):
        root = self.logic.databaseRoot()
        name = qt.QInputDialog.getText(slicer.util.mainWindow(), "New FastSurfer MRI volume database",
                                       f"Name (a folder in {root}):")
        if not name or not str(name).strip():
            return
        files = neuro.atlasFiles(neuro.DEFAULT_SPACE)
        templateMl = None
        try:
            mask = self.logic.loadAtlasVolume(files[neuro.BRAIN_MASK])
            templateMl = mdb.maskVolumeMl(slicer.util.arrayFromVolume(mask), _ijkToRas(mask))
        except Exception:       # noqa: BLE001 - noted in the header only
            logging.warning("Neuro MRI DB: the template's brain mask not read", exc_info=True)
        try:
            os.makedirs(root, exist_ok=True)
            folder, _ = mdb.createDatabase(root, str(name), space=neuro.DEFAULT_SPACE, templateMl=templateMl,
                                           templateMask=files.get(neuro.BRAIN_MASK, ""))
        except Exception as error:      # noqa: BLE001 - shown
            slicer.util.errorDisplay(f"Could not make the database:\n{error}", windowTitle="MRI volumes")
            return
        qt.QSettings().setValue(SETTINGS_LAST_MRI_DB, folder)
        self.mriDbCombo.setCurrentIndex(0)      # the new one picked through the settings
        self._fillMriDatabases()
        self._updateMriVolumeBox()

    def onComputeMriModel(self):
        folder = self._mriDatabase()
        if not folder:
            return
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            model = mdb.computeModel(folder)
        except Exception as error:      # noqa: BLE001 - shown
            logging.exception("Neuro MRI DB: the model failed")
            slicer.util.errorDisplay(f"Could not compute the model:\n{error}", windowTitle="MRI volumes")
            return
        finally:
            qt.QApplication.restoreOverrideCursor()
        parts = [f"{mdb.sexTitle(s)}: n = {g['n']}, age {g['ageRange'][0]:g}-{g['ageRange'][1]:g}"
                 for s, g in model["sexes"].items()]
        slicer.util.infoDisplay("Model computed.\n" + "\n".join(parts + model["notes"]) + f"\n\nFiles: "
                                f"{os.path.join(folder, mdb.STATS_DIR)}", windowTitle="MRI volumes")
        self._fillMriDatabases()
        self._updateMriVolumeBox()

    def onAddToMriDatabase(self):
        folder = self._mriDatabase()
        header = mdb.readHeader(folder) if folder else None
        t1, volumes = self.anatomy(), self._mriVolumes()
        if header is None or t1 is None or not volumes:
            slicer.util.warningDisplay("Pick an MRI volume database and make the FastSurfer regions of the T1 first.",
                                       windowTitle="Add to FastSurfer MRI DB")
            return
        subjectId = self.mriSubjectEdit.text.strip()
        try:
            subjectId = mdb.checkSubjectId(subjectId)
        except ValueError as error:
            slicer.util.warningDisplay(str(error), windowTitle="Add to FastSurfer MRI DB")
            return
        age, sex = self._reviewAgeAndSex()
        if age is None or not mdb.parseSex(sex):
            slicer.util.warningDisplay("The age and the sex (men / women) are needed: enter them on the Data step.",
                                       windowTitle="Add to FastSurfer MRI DB")
            return
        notes = []
        segmentation = self.node("Segmentation")
        if segmentation is not None and self.logic.regionsEdited(segmentation):
            notes.append("The regions were edited by hand: the volumes are FastSurfer's own (the labels), not the "
                         "edited segments.")
        replace = mdb.hasSubject(folder, subjectId)
        if replace:
            notes.append(f"Subject '{subjectId}' is already in the database: it will be replaced.")
        text = (f"Add '{t1.GetName()}' to '{header['name']}' as '{subjectId}' "
                f"({'man' if mdb.parseSex(sex) == 'M' else 'woman'}, age {age:g}, dataset "
                f"'{self.mriDatasetEdit.text.strip() or '-'}')?\n\nStored: the structure volumes, the FastSurfer "
                "labels" + (" and the T1" if self.mriStoreT1Check.checked else "") + "; eTIV from the T1 (Rigid + "
                "Affine to the template, once).")
        if notes:
            text += "\n\n" + "\n".join("- " + n for n in notes)
        if not slicer.util.confirmOkCancelDisplay(text, windowTitle="Add to FastSurfer MRI DB"):
            return
        try:
            etiv = self._etivWithCursor(t1)
            row = self.addMriSubject(folder, subjectId, t1, volumes, age, sex, etiv,
                                     dataset=self.mriDatasetEdit.text.strip(),
                                     storeT1=bool(self.mriStoreT1Check.checked), replace=replace)
        except Exception as error:      # noqa: BLE001 - shown
            logging.exception("Neuro MRI DB: could not add the subject")
            slicer.util.errorDisplay(f"Could not add the subject:\n{error}", windowTitle="Add to FastSurfer MRI DB")
            return
        note = self._etivNote(etiv)
        self.mriAddLabel.text = (f"'{row['id']}' added to '{header['name']}' (now {mdb.subjectCount(folder)} "
                                 f"subjects; eTIV {etiv['etivMl']:.0f} mL). Compute the model again."
                                 + (" " + note if note else ""))
        self._fillMriDatabases()
        self._updateMriVolumeBox()

    def addMriSubject(self, folder, subjectId, t1, volumes, age, sex, etiv, dataset="", storeT1=False,
                      replace=False):
        """Write a subject into an MRI volume database (also usable from a batch script): volumes, labels, T1."""
        row = {"id": subjectId, "age": age, "sex": sex, "dataset": dataset, "etivMl": f"{etiv['etivMl']:.2f}",
               "etivDet": f"{etiv['det']:.6f}", "source": t1.GetName()}
        labels = self.node(FASTSURFER_LABELS_ROLE)
        row = mdb.addSubject(folder, row, volumes, replace=replace)
        if labels is not None:
            relative = mdb.labelsFileName(row["id"])
            if self._saveMriCopy(labels, os.path.join(folder, relative)):
                row["labelsFile"] = relative
                row["weights"] = labels.GetAttribute("DeepNeuroSeg.Weights") or ""
        if storeT1:
            relative = mdb.t1FileName(row["id"])
            if self._saveMriCopy(t1, os.path.join(folder, relative)):
                row["t1File"] = relative
        rows = [r if r.get("id") != row["id"] else row for r in mdb.readSubjects(folder)]
        mdb.writeSubjects(folder, rows)
        return row

    @staticmethod
    def _saveMriCopy(node, path):
        """A copy of the node saved to path (the node's own storage untouched)."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        className = node.GetClassName()
        copy = slicer.mrmlScene.AddNewNodeByClass(className, "MRI DB copy (temporary)")
        try:
            copy.SetIJKToRASMatrix(_vtkMatrix(_ijkToRas(node)))
            copy.SetAndObserveImageData(node.GetImageData())
            ok = slicer.util.saveNode(copy, path, {"useCompression": 1})
            if not ok:
                logging.warning(f"Neuro MRI DB: could not write {path}")
            return bool(ok)
        finally:
            storage = copy.GetStorageNode()
            slicer.mrmlScene.RemoveNode(copy)
            if storage is not None and slicer.mrmlScene.IsNodePresent(storage):
                slicer.mrmlScene.RemoveNode(storage)

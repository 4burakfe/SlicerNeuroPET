"""
Step 2: CT/MR registration (optional).

Part of the Static Neuro PET/SPECT module (StaticNeuroPET.py): the methods of RegistrationPageMixin, mixed into
StaticNeuroPETWidget there.
"""

import logging

import ctk
import numpy as np
import qt
import slicer

from DICOMGatedDynamicPETLib import registration as reg
from DICOMGatedDynamicPETLib.hardendialog import hardenDialog
from NeuroWorkflowLib.base import REG_FUSION_OPACITY, REG_INITIALIZATION, _button, _ijkToRas, _percentiles

from StaticNeuroPETLib.constants import REG_LINEAR


class RegistrationPageMixin:
    """The page registration methods of StaticNeuroPETWidget."""

    # --- page 2: CT/MR registration --------------------------------------------------------------
    def _buildRegPage(self):
        from DynamicPETRegistration import iterativeOptions
        page = qt.QWidget()
        layout = qt.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        box = qt.QGroupBox("Registration to the CT / MR")
        form = qt.QFormLayout(box)
        self.regInfo = qt.QLabel()
        self.regInfo.wordWrap = True
        form.addRow(self.regInfo)
        # the patient's own CT / MR: rigid by default, affine selectable (no deformable); iterative multi-resolution
        # by default, BRAINSFit selectable (Burak 2026-12-16: to compare its rigid)
        self.regEngineCombo = qt.QComboBox()
        for title, key in reg.ENGINES:
            self.regEngineCombo.addItem(title, key)
        # BRAINSFit by default (Burak 2026-12-16: its rigid did better on PET to T1)
        self.regEngineCombo.setCurrentIndex(self.regEngineCombo.findData(reg.ENGINE_BRAINSFIT))
        self.regEngineCombo.toolTip = (
            "BRAINSFit (Slicer's General Registration; default) or iterative multi-resolution, both rigid or affine "
            "as set below. With BRAINSFit the resolution, quality and brain mask rows do not apply.")
        form.addRow("Method:", self.regEngineCombo)
        self.regIterativeBox = qt.QWidget()
        iterativeForm = qt.QFormLayout(self.regIterativeBox)
        iterativeForm.setContentsMargins(0, 0, 0, 0)
        # the iterative engine (when picked): 1 mm last level, Thorough (Burak 2026-12-16)
        self.regIterative = iterativeOptions(iterativeForm, linear=REG_LINEAR, deformable=False, spacingMm=1.0,
                                             quality="Thorough")
        for key in ("deformable", "grid"):        # rigid by default (affine can be picked), no deformable passes
            self._setRowVisible(self.regIterative[key], False)
        form.addRow(self.regIterativeBox)
        self.regInitCombo = qt.QComboBox()
        for title, mode in reg.INITIALIZATIONS:
            self.regInitCombo.addItem(title, mode)
        # centres of mass (Burak 2026-12-16; real centres of mass in the iterative engine, regSettings)
        self.regInitCombo.setCurrentIndex(max(0, self.regInitCombo.findData(REG_INITIALIZATION)))
        form.addRow("Initialization:", self.regInitCombo)
        # the comparison kept inside the brain of the T1 (FastSurfer; NeuroWorkflowLib.brainreg): the skull base, the
        # scalp and the neck do not pull the PET (Burak 2026-12-16)
        self.regMaskCheck = qt.QCheckBox("Compare inside the brain only (FastSurfer brain mask of the T1)")
        self.regMaskCheck.toolTip = (
            "The registration compares the PET with the T1 only inside the brain of the T1 (grown by a few mm, "
            "as set in the Dynamic workflow; default 5 mm). The mask comes from the FastSurfer labels when they are "
            "in the scene, else from a quick FastSurfer pass (the coronal network alone: seconds on a GPU, a minute "
            "or two on the CPU), made once per T1 when Register is pressed. T1 MR only.")
        form.addRow(self.regMaskCheck)
        self._regMaskTouched = False
        self.regMaskCheck.connect("toggled(bool)", lambda on: setattr(self, "_regMaskTouched",
                                                                      not getattr(self, "_regMaskSyncing", False)))
        self.registerButton = _button("Register")
        self.registerButton.toolTip = "Register the image to the CT/MR and show it in the registration layout"
        form.addRow(self.registerButton)
        row = qt.QHBoxLayout()
        self.regManualButton = qt.QPushButton("Correct manually")
        self.regManualButton.checkable = True
        self.regRevertButton = _button("Revert", "revert")
        self.regRevertButton.toolTip = ("Before Harden: drop the registration. After Harden: remove the registered "
                                        "image (or put an overwritten one back).")
        self.regHardenButton = _button("Harden", "harden")
        self.regHardenButton.toolTip = "Resample the image onto the CT/MR field of view"
        row.addWidget(self.regManualButton)
        row.addWidget(self.regRevertButton)
        row.addWidget(self.regHardenButton)
        form.addRow(row)
        self.regLabel = qt.QLabel("Not registered. This step is optional (e.g. skip it for a PET/MR, or when "
                                  "normalizing the PET/SPECT itself).")
        self.regLabel.wordWrap = True
        self.regLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        form.addRow(self.regLabel)
        layout.addWidget(box)
        viewBox = ctk.ctkCollapsibleButton()
        viewBox.text = "View"
        viewBox.collapsed = True
        view = qt.QFormLayout(viewBox)
        self.regOpacity = ctk.ctkSliderWidget()
        self.regOpacity.minimum, self.regOpacity.maximum = 0.0, 1.0
        self.regOpacity.singleStep, self.regOpacity.decimals = 0.05, 2
        self.regOpacity.value = REG_FUSION_OPACITY
        view.addRow("Fusion opacity:", self.regOpacity)
        self.regCheckerCheck = qt.QCheckBox("Checkerboard column")
        view.addRow(self.regCheckerCheck)
        layout.addWidget(viewBox)
        layout.addStretch(1)
        self.regEngineCombo.connect("currentIndexChanged(int)", lambda i: self._updateRegEngine())
        self.registerButton.connect("clicked()", self.onRegister)
        self.regManualButton.connect("toggled(bool)", lambda on: self.regSession and
                                     self.regSession.setManualHandles(on))
        self.regRevertButton.connect("clicked()", self.onRegRevert)
        self.regHardenButton.connect("clicked()", self.onRegHarden)
        self.regOpacity.connect("valueChanged(double)", lambda v: self.regSession and
                                self.regSession.setFusionOpacity(v))
        self.regCheckerCheck.connect("toggled(bool)", lambda on: self.regSession and
                                     self.regSession.setShowCheckerboard(on))
        self._updateRegEngine()
        return page

    def _syncRegMaskCheck(self):
        """The brain mask check offered for a T1 (DeepNeuroSeg loaded); off by default, the user turns it on (Burak
        2026-12-16)."""
        if not hasattr(self, "regMaskCheck"):
            return
        problem = self.brainMaskProblem()
        self.regMaskCheck.enabled = not problem
        self.regMaskCheck.toolTip = self.regMaskCheck.toolTip.split("\n\nNot available")[0] + (
            f"\n\nNot available: {problem}" if problem else "")
        self._regMaskSyncing = True
        try:
            if problem:
                self.regMaskCheck.checked = False
        finally:
            self._regMaskSyncing = False

    def _regEngine(self):
        return self.regEngineCombo.currentData or reg.ENGINE_ITERATIVE

    def _updateRegEngine(self):
        self.regIterativeBox.visible = True         # rigid or affine (both engines)
        iterative = self._regEngine() == reg.ENGINE_ITERATIVE
        for key in ("spacing", "quality"):          # the iterative engine's own
            self._setRowVisible(self.regIterative[key], iterative)
        if hasattr(self, "regMaskCheck"):
            self.regMaskCheck.visible = iterative

    def regSettings(self):
        from DynamicPETRegistration import DynamicPETRegistrationLogic, iterativeSettings
        settings = DynamicPETRegistrationLogic.defaultSettings()
        settings["initialization"] = self.regInitCombo.currentData
        # the patient's own CT / MR: iterative, rigid by default or affine (no deformable)
        linear = self.regIterative["linear"].currentData or REG_LINEAR
        if self._regEngine() == reg.ENGINE_BRAINSFIT:      # BRAINSFit: Rigid, or Rigid then Affine
            steps = ["Rigid"] if linear == "Rigid" else ["Rigid", "Affine"]
            settings.update(engine=reg.ENGINE_BRAINSFIT, steps=steps, resample=reg.resampleFlags(steps))
            return settings
        settings.update(iterativeSettings(self.regIterative), engine=reg.ENGINE_ITERATIVE,
                        iterativeLinear=linear, iterativeDeformable=False)
        settings["steps"] = reg.iterativeSteps(linear, False)
        settings["centreOfMass"] = True     # "Centers of mass": the images' centres of mass (PET4D sitkreg)
        return settings

    def onRegister(self):
        volume, anatomy = self.volume(), self.anatomy()
        if volume is None or anatomy is None:
            slicer.util.warningDisplay("Pick the PET / SPECT and the CT/MR in step 1.", windowTitle="Registration")
            return
        settings = self.regSettings()
        mask = None
        if self.regMaskCheck.checked and self.regMaskCheck.enabled and settings.get("engine") == reg.ENGINE_ITERATIVE:
            mask = self.registrationBrainMask(anatomy)
            if mask is None:
                return
            settings["fixedMask"] = (slicer.util.arrayFromVolume(mask) > 0, _ijkToRas(mask))
        self._clearRegistration()
        dialog = slicer.util.createProgressDialog(windowTitle="Registration", labelText="Registering...",
                                                  maximum=len(settings["steps"]))

        def progress(index, total, text):
            dialog.setValue(index)
            dialog.setLabelText(f"Registering: {text}")
            slicer.app.processEvents()
            return not dialog.wasCanceled

        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            result = self.logic.registerToAnatomy(volume, anatomy, settings, progress)
        except Exception as error:
            logging.exception("Static Neuro: registration failed")
            slicer.util.errorDisplay(f"Registration failed:\n{error}")
            return
        finally:
            qt.QApplication.restoreOverrideCursor()
            dialog.close()
            dialog.deleteLater()
        if not result["steps"]:
            self._dropResult(result)
            self.regLabel.text = "Stopped before the first step."
            self._updateRegButtons()
            return
        self.regResult = result
        self._openRegSession()
        lines = reg.summaryLines(result["steps"], result["linear"], result["center"], result["deformation"])
        notes = result.get("notes") or []
        self.regLabel.text = (f"'{volume.GetName()}' registered to '{anatomy.GetName()}'"
                              + (" (stopped)" if result["stopped"] else "") + ":\n" + "\n".join(lines)
                              + ("\n" + " ".join(notes) if notes else "")
                              + (f"\nCompared inside '{mask.GetName()}' only ({self.brainMaskText(mask)})."
                                 if mask is not None else "")
                              + "\nCheck it in the views, correct it by hand if needed, then Harden.")
        self._updateRegButtons()
        if self.regSession is not None:         # Burak 2026-12-16: the move / rotate handles shown right away
            self.regManualButton.checked = True

    @staticmethod
    def _dropResult(result):
        bspline = (result or {}).get("bspline")
        if bspline is not None and slicer.mrmlScene.IsNodePresent(bspline):
            slicer.mrmlScene.RemoveNode(bspline)

    def _openRegSession(self):
        from DynamicPETRegistration import RegistrationSession, DynamicPETRegistrationWidget
        self._closeRegSession()
        volume, anatomy = self.volume(), self.anatomy()
        if self.regResult is None or volume is None or anatomy is None:
            return
        if DynamicPETRegistrationWidget._closeOtherModules() is False:
            return              # Review/Edit has unsaved edits and the user keeps it open
        session = None
        try:
            session = RegistrationSession(anatomy, rows=reg.SAGITTAL_ROWS)     # the brain: sagittal below
            session.fusionOpacity = self.regOpacity.value
            session.showCheckerboard = self.regCheckerCheck.checked
            session.open(volume)
            session.setRegistration(self.regResult["linear"], self.regResult["bspline"])
            session.setFixedWindow(*_percentiles(anatomy))
            self.regSession = session
        except Exception as error:
            logging.exception("Static Neuro: could not open the registration layout")
            if session is not None:
                self._closeHalfOpen(session)
            slicer.util.errorDisplay(f"Could not open the registration layout:\n{error}")

    def _closeRegSession(self):
        if self.regSession is not None:
            if self.regManualButton.checked:
                self.regManualButton.blockSignals(True)
                self.regManualButton.checked = False
                self.regManualButton.blockSignals(False)
            self.regSession.close()
            self.regSession = None

    def _clearRegistration(self):
        """Drop a pending (not hardened) registration."""
        if not hasattr(self, "regLabel"):
            return
        self._closeRegSession()
        if self.regResult is not None:
            self._dropResult(self.regResult)
            self.regResult = None
            self.regLabel.text = "Not registered."
        self._updateRegButtons()

    def _updateRegButtons(self):
        if not hasattr(self, "regHardenButton"):
            return
        pending = self.regResult is not None and self.regSession is not None
        self.regHardenButton.enabled = pending
        self.regManualButton.enabled = pending
        self.regRevertButton.enabled = pending or self.regUndo is not None
        self.registerButton.enabled = self.volume() is not None and self.anatomy() is not None
        volume, anatomy = self.volume(), self.anatomy()
        if volume is None:
            self.regInfo.text = "Pick the PET / SPECT in step 1."
        elif anatomy is None:
            self.regInfo.text = "No CT/MR picked in step 1: skip this step."
        elif self.logic.petInAnatomySpace(volume, anatomy):
            self.regInfo.text = f"'{volume.GetName()}' is registered to '{anatomy.GetName()}'."
        else:
            self.regInfo.text = f"Register '{volume.GetName()}' to '{anatomy.GetName()}'."

    def onRegHarden(self):
        volume, anatomy = self.volume(), self.anatomy()
        if self.regResult is None or self.regSession is None or volume is None or anatomy is None:
            return
        text = (f"Resample '{volume.GetName()}' through the registration onto the field of view of "
                f"'{anatomy.GetName()}', grown to the image's where it is larger (not with the CT/MR grid option)."
                "\n\nSave separately (default) keeps the original next to the registered image.")
        choice = hardenDialog("Harden registration", text, reg.OUTPUT_GRIDS, reg.gridSpacing(_ijkToRas(volume)),
                              [("Save separately", reg.SAVE_SEPARATELY), ("Overwrite", reg.OVERWRITE)],
                              slicer.util.mainWindow())
        if choice is None:
            return
        description = (f"Registered to {anatomy.GetName()} ({reg.stepsText(self.regResult['steps'])}"
                       + ("" if np.allclose(self.regSession.manualMatrix(), np.eye(4)) else ", corrected by hand")
                       + ")")
        self.regManualButton.checked = False
        qt.QApplication.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            undo, node = self.logic.hardenRegistration(volume, anatomy, self.regSession.linear, choice["action"],
                                                       choice["grid"], choice["spacing"], choice["interpolation"],
                                                       description)
        except Exception as error:
            logging.exception("Static Neuro: could not harden the registration")
            slicer.util.errorDisplay(f"Could not harden the registration:\n{error}")
            return
        finally:
            qt.QApplication.restoreOverrideCursor()
        self._clearRegistration()
        self.regUndo = {"undo": undo, "previous": volume}
        self.setNode("Sequence", node)
        self._clearNormalization()
        self.regLabel.text = (description + ".\n" + (f"Overwrote '{volume.GetName()}'" if choice["action"] ==
                                                     reg.OVERWRITE else f"Saved as '{node.GetName()}'") + ".")
        try:
            slicer.util.setSliceViewerLayers(background=anatomy, foreground=node, foregroundOpacity=0.5, fit=True)
        except Exception:
            pass
        self._updateRegButtons()
        self.refresh()

    def onRegRevert(self):
        if self.regResult is not None:
            self._clearRegistration()
            self.regLabel.text = "Not registered."
            return
        if self.regUndo is None:
            return
        record = self.regUndo
        try:
            self.logic.revertHarden(record["undo"])
        except Exception as error:
            logging.exception("Static Neuro: could not revert the registration")
            slicer.util.errorDisplay(f"Could not revert the registration:\n{error}")
            return
        if slicer.mrmlScene.IsNodePresent(record["previous"]):
            self.setNode("Sequence", record["previous"])
        self.regUndo = None
        self._clearNormalization()
        self.regLabel.text = "Reverted: the image is as it was."
        self._updateRegButtons()
        self.refresh()

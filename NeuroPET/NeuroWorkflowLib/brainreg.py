"""
PET to T1 registration limited to the brain (Burak 2026-12-16): the comparison of the iterative engine kept inside a
brain mask of the patient's T1 (FastSurfer: the labels when they are in the scene already, else DeepNeuroSeg's quick
mask, the coronal network alone), so the skull base, the scalp and the neck do not pull the PET; and, for a dynamic
series, the mean of the early frames (perfusion-like, the grey matter bright) offered as the image registered.

BrainRegistrationMixin is mixed into the workflow widgets (Dynamic: a box under the embedded PET4D registration panel;
Static: a check on the registration page).
"""

import logging

import ctk
import numpy as np
import qt
import slicer
import vtk

from NeuroPETLib import fastsurfer as fsr

NEURO_PREFIX = "DynamicPET.Neuro."
BRAIN_MASK_ROLE = "RegistrationBrainMask"
EARLY_MEAN_ROLE = "RegistrationEarlyMean"
MASK_SOURCE_ATTRIBUTE = NEURO_PREFIX + "BrainMaskSource"        # ID of the T1 the mask was made from
MASK_KIND_ATTRIBUTE = NEURO_PREFIX + "BrainMaskKind"            # MASK_FROM_LABELS / MASK_QUICK
MASK_DILATION_ATTRIBUTE = NEURO_PREFIX + "BrainMaskDilationMm"
EARLY_KEY_ATTRIBUTE = NEURO_PREFIX + "EarlyMeanKey"             # "sequence ID|start|end"
MASK_FROM_LABELS, MASK_QUICK = "labels", "quick"
MASK_KIND_TITLES = {MASK_FROM_LABELS: "FastSurfer labels", MASK_QUICK: "quick FastSurfer mask"}
DEFAULT_MASK_DILATION_MM = 5.0      # a rim of CSF / skull kept: the cortex's edge on the PET is part of the match
DEFAULT_EARLY_WINDOW_MIN = (1.0, 10.0)      # after the bolus peak in the vessels, before the late (specific) frames
SETTINGS_MASK_DILATION = "NeuroPET/RegistrationBrainMaskDilationMm"
SETTINGS_EARLY_WINDOW = "NeuroPET/RegistrationEarlyWindowMin"
SETTINGS_FASTSURFER_DEVICE = "NeuroPET/FastSurferDevice"


def maskLabelNode(t1, maskKji, ijkToRas, kind, dilateMm, node=None):
    """The brain mask as a hidden label map (not saved with the scene) tagged with its T1."""
    scene = slicer.mrmlScene
    if node is None or not scene.IsNodePresent(node):
        node = scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode",
                                       scene.GenerateUniqueName(f"{t1.GetName()} brain mask (registration)"))
    matrix = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            matrix.SetElement(r, c, float(ijkToRas[r][c]))
    node.SetIJKToRASMatrix(matrix)
    slicer.util.updateVolumeFromArray(node, np.ascontiguousarray(maskKji, dtype=np.uint8))
    node.SetHideFromEditors(True)
    node.SetSaveWithScene(False)
    node.SetAttribute(MASK_SOURCE_ATTRIBUTE, t1.GetID())
    node.SetAttribute(MASK_KIND_ATTRIBUTE, kind)
    node.SetAttribute(MASK_DILATION_ATTRIBUTE, f"{dilateMm:g}")
    return node


class BrainRegistrationMixin:
    """The brain mask and early-frame options of the CT/MR registration step (a NeuroWorkflowWidget)."""

    # --- the mask --------------------------------------------------------------------------------------------
    def brainMaskProblem(self):
        """'' when a FastSurfer brain mask can be made for the CT/MR, else why not."""
        reason = fsr.unavailableReason()
        if reason:
            return reason
        anatomy = self.anatomy()
        if anatomy is None:
            return "Pick the patient's T1 MR as the CT / MR first (Data step)."
        contrast = self._anatomyContrast()[0]
        if contrast != fsr.CONTRAST:
            return (f"The CT / MR is {contrast or 'not recognised'}: the brain mask is made by FastSurfer on a "
                    "T1-weighted MR (set the Contrast to T1 in the Data step when it is one).")
        return ""

    def _maskDilationMm(self):
        try:
            return float(qt.QSettings().value(SETTINGS_MASK_DILATION) or DEFAULT_MASK_DILATION_MM)
        except (TypeError, ValueError):
            return DEFAULT_MASK_DILATION_MM

    def cachedBrainMask(self, t1):
        node = self.node(BRAIN_MASK_ROLE)
        if node is None or t1 is None or not slicer.mrmlScene.IsNodePresent(node):
            return None
        if node.GetAttribute(MASK_SOURCE_ATTRIBUTE) != t1.GetID():
            return None
        if node.GetAttribute(MASK_DILATION_ATTRIBUTE) != f"{self._maskDilationMm():g}":
            return None
        # quick mask made before FastSurfer ran: the labels are better, made again from them
        if node.GetAttribute(MASK_KIND_ATTRIBUTE) == MASK_QUICK and self._fastSurferLabels(t1) is not None:
            return None
        return node

    def registrationBrainMask(self, t1):
        """The brain mask of the T1 for the registration (grown by the dilation): kept in the scene, else from the
        FastSurfer labels when they are there, else DeepNeuroSeg's quick mask (the coronal network alone: seconds on
        a GPU, a minute or two on the CPU; asks for PyTorch and the weights). None when not made (the problem
        shown)."""
        if t1 is None:
            return None
        node = self.cachedBrainMask(t1)
        if node is not None:
            return node
        dilateMm = self._maskDilationMm()
        labels = self._fastSurferLabels(t1)
        if labels is not None:
            mask = slicer.util.arrayFromVolume(labels) > 0
            matrix = vtk.vtkMatrix4x4()
            labels.GetIJKToRASMatrix(matrix)
            ijkToRas = [[matrix.GetElement(r, c) for c in range(4)] for r in range(4)]
            kind = MASK_FROM_LABELS
        else:
            problem = self.brainMaskProblem()
            if problem:
                slicer.util.errorDisplay(problem, windowTitle="Brain mask")
                return None
            module = fsr.segModule()
            segLogic = module.DeepNeuroSegLogic()
            if not hasattr(segLogic, "runBrainMask"):
                slicer.util.errorDisplay("This DeepNeuroSeg has no quick brain mask yet: update the extension (or "
                                         "run FastSurfer in the Regions step first).", windowTitle="Brain mask")
                return None
            if not self._ensureTorchAndWeights(segLogic):
                return None
            dialog = qt.QProgressDialog("Brain mask ...", "Cancel", 0, 1000, slicer.util.mainWindow())
            dialog.setWindowTitle("Brain mask (FastSurfer)")
            dialog.setWindowModality(qt.Qt.WindowModal)
            dialog.minimumDuration = 0
            dialog.show()
            slicer.app.processEvents()

            def progress(fraction, text):
                dialog.setValue(int(1000 * max(0.0, min(1.0, fraction))))
                dialog.setLabelText(f"Brain mask: {text}")
                slicer.app.processEvents()

            device = qt.QSettings().value(SETTINGS_FASTSURFER_DEVICE) or "auto"
            try:
                result = segLogic.runBrainMask(t1, device=device, progress=progress,
                                               cancel=lambda: dialog.wasCanceled)
            except Exception as error:      # noqa: BLE001 - shown
                if isinstance(error, getattr(module, "Cancelled", ())):
                    return None
                logging.exception("Neuro: the FastSurfer brain mask failed")
                message = str(error)
                if "out of memory" in message.lower():
                    message += "\n\nTry 'Run on: CPU' (Regions step)."
                slicer.util.errorDisplay(f"The brain mask failed:\n{message}", windowTitle="Brain mask")
                return None
            finally:
                dialog.close()
                dialog.deleteLater()
            mask = np.transpose(np.asarray(result["mask"]) > 0, (2, 1, 0))       # [i, j, k] -> [k, j, i]
            ijkToRas = np.asarray(result["vox2ras"], dtype=float)
            kind = MASK_QUICK
            logging.info(f"Neuro: quick FastSurfer brain mask of '{t1.GetName()}' in "
                         f"{float(result.get('seconds') or 0):.0f} s on {result.get('device')}")
        node = maskLabelNode(t1, fsr.dilatedMask(mask, ijkToRas, dilateMm), ijkToRas, kind, dilateMm,
                             self.node(BRAIN_MASK_ROLE))
        self.setNode(BRAIN_MASK_ROLE, node)
        return node

    @staticmethod
    def brainMaskText(node):
        if node is None:
            return ""
        kind = MASK_KIND_TITLES.get(node.GetAttribute(MASK_KIND_ATTRIBUTE), "brain mask")
        return f"{kind}, grown {node.GetAttribute(MASK_DILATION_ATTRIBUTE) or '0'} mm"

    # --- the early frames (Dynamic) ----------------------------------------------------------------------------
    def _earlyWindow(self):
        spins = getattr(self, "brainRegStartSpin", None), getattr(self, "brainRegEndSpin", None)
        if spins[0] is None:
            return DEFAULT_EARLY_WINDOW_MIN
        start, end = float(spins[0].value), float(spins[1].value)
        return (min(start, end), max(start, end))

    def earlyMeanVolume(self, sequence):
        """The duration-weighted mean of the frames whose middle lies in the window (kept while the series and the
        window are the same). Returns (node, title) or (None, '')."""
        if sequence is None:
            return None, ""
        start, end = self._earlyWindow()
        key = f"{sequence.GetID()}|{start:g}|{end:g}|{sequence.GetNumberOfDataNodes()}"
        node = self.node(EARLY_MEAN_ROLE)
        if node is not None and slicer.mrmlScene.IsNodePresent(node) and node.GetAttribute(EARLY_KEY_ATTRIBUTE) == key:
            return node, node.GetAttribute(NEURO_PREFIX + "EarlyMeanTitle") or node.GetName()
        if node is not None and slicer.mrmlScene.IsNodePresent(node):
            self._dropEarlyReference(node)
            slicer.mrmlScene.RemoveNode(node)
        node, frames = self.logic.windowImage(sequence, start, end)
        title = f"Early frames mean, {start:g}-{end:g} min (frames {frames})"
        node.SetName(slicer.mrmlScene.GenerateUniqueName(f"{sequence.GetName()} early mean {start:g}-{end:g} min"))
        node.SetAttribute(EARLY_KEY_ATTRIBUTE, key)
        node.SetAttribute(NEURO_PREFIX + "EarlyMeanTitle", title)
        self.setNode(EARLY_MEAN_ROLE, node)
        return node, title

    def _dropEarlyReference(self, node):
        widget = self._brainRegPanelWidget()
        remove = getattr(widget, "removeReferenceVolume", None) if widget is not None else None
        if callable(remove) and node is not None:
            remove(node)

    # --- the Dynamic step's box under the embedded PET4D panel ---------------------------------------------------
    def _brainRegPanelWidget(self):
        from NeuroWorkflowLib.base import STEP_REG
        return self.stepWidget(STEP_REG) if hasattr(self, "stepWidget") else None

    def _brainRegBox(self):
        """The box under the embedded CT/MR registration panel (made once; shown only while the step is shown)."""
        box = getattr(self, "brainRegBox", None)
        if box is not None:
            return box
        from NeuroWorkflowLib.base import STEP_REG
        panel = self.embedded.get(STEP_REG) if hasattr(self, "embedded") else None
        layout = panel.layout() if panel is not None else None
        if layout is None:
            return None
        box = ctk.ctkCollapsibleButton()
        box.text = "PET to T1: brain only, early frames (Mergen Neuro PET)"
        form = qt.QFormLayout(box)
        self.brainRegMaskCheck = qt.QCheckBox("Compare inside the brain only (FastSurfer brain mask of the T1)")
        self.brainRegMaskCheck.toolTip = (
            "The registration compares the PET with the T1 only inside the brain of the T1 (grown by a few mm), so "
            "the skull base, the scalp, the neck and the face do not pull it. The mask comes from the FastSurfer "
            "labels when they are in the scene, else from a quick FastSurfer pass (the coronal network alone: "
            "seconds on a GPU, a minute or two on the CPU). Made once per T1.")
        form.addRow(self.brainRegMaskCheck)
        self.brainRegDilationSpin = qt.QDoubleSpinBox()
        self.brainRegDilationSpin.setRange(0.0, 20.0)
        self.brainRegDilationSpin.setSingleStep(1.0)
        self.brainRegDilationSpin.decimals = 0
        self.brainRegDilationSpin.suffix = " mm"
        self.brainRegDilationSpin.value = self._maskDilationMm()
        self.brainRegDilationSpin.toolTip = "The brain mask grown by this much (a rim of CSF / skull kept)"
        form.addRow("Mask grown by:", self.brainRegDilationSpin)
        self.brainRegEarlyCheck = qt.QCheckBox("Register the mean of the early frames")
        self.brainRegEarlyCheck.toolTip = (
            "The image registered is the duration-weighted mean of the frames whose middle lies in the window "
            "(perfusion-like: the grey matter bright, little specific binding), added to the reference list of the "
            "panel above. The transform found moves the whole series as usual.")
        form.addRow(self.brainRegEarlyCheck)
        row = qt.QHBoxLayout()
        window = qt.QSettings().value(SETTINGS_EARLY_WINDOW)
        try:
            start, end = (float(v) for v in str(window).split(",")) if window else DEFAULT_EARLY_WINDOW_MIN
        except ValueError:
            start, end = DEFAULT_EARLY_WINDOW_MIN
        self.brainRegStartSpin, self.brainRegEndSpin = qt.QDoubleSpinBox(), qt.QDoubleSpinBox()
        for spin, value in ((self.brainRegStartSpin, start), (self.brainRegEndSpin, end)):
            spin.setRange(0.0, 600.0)
            spin.setSingleStep(0.5)
            spin.decimals = 1
            spin.suffix = " min"
            spin.value = value
        row.addWidget(self.brainRegStartSpin)
        row.addWidget(qt.QLabel("to"))
        row.addWidget(self.brainRegEndSpin)
        row.addStretch(1)
        form.addRow("Frames (middle) from:", row)
        self.brainRegLabel = qt.QLabel()
        self.brainRegLabel.wordWrap = True
        self.brainRegLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        form.addRow(self.brainRegLabel)
        last = layout.itemAt(layout.count() - 1) if layout.count() else None
        if last is not None and last.spacerItem() is not None:
            layout.insertWidget(layout.count() - 1, box)       # above the panel's closing stretch
        else:
            layout.addWidget(box)
        self.brainRegBox = box
        self._brainRegTouched = set()
        self.brainRegMaskCheck.connect("toggled(bool)", lambda on: self._onBrainRegToggled("mask"))
        self.brainRegEarlyCheck.connect("toggled(bool)", lambda on: self._onBrainRegToggled("early"))
        self.brainRegDilationSpin.connect("editingFinished()", self._onBrainRegDilation)
        self.brainRegStartSpin.connect("editingFinished()", self._onBrainRegWindow)
        self.brainRegEndSpin.connect("editingFinished()", self._onBrainRegWindow)
        return box

    def _onBrainRegToggled(self, which):
        if getattr(self, "_brainRegSyncing", False):
            return
        self._brainRegTouched.add(which)
        self._applyBrainReg()

    def _onBrainRegDilation(self):
        qt.QSettings().setValue(SETTINGS_MASK_DILATION, f"{self.brainRegDilationSpin.value:g}")
        if self.brainRegMaskCheck.checked:
            self._applyBrainReg()

    def _onBrainRegWindow(self):
        start, end = self._earlyWindow()
        qt.QSettings().setValue(SETTINGS_EARLY_WINDOW, f"{start:g},{end:g}")
        if self.brainRegEarlyCheck.checked:
            self._applyBrainReg()

    def _showBrainRegBox(self, shown):
        """The step entered (shown) or left: the box shown / hidden; entered: the panel given the mask and the early
        mean when checked (both off by default, Burak 2026-12-16: the summed image registered better than the early
        mean; the user turns them on); left: the standalone PET4D module gets no mask."""
        try:
            box = self._brainRegBox() if shown else getattr(self, "brainRegBox", None)
            if box is None:
                return
            box.visible = bool(shown)
            widget = self._brainRegPanelWidget()
            if not shown:
                if widget is not None and hasattr(widget, "setFixedMask"):
                    widget.setFixedMask(None)
                if widget is not None and hasattr(widget, "beforeRegister"):
                    widget.beforeRegister = None
                return
            if widget is None or not hasattr(widget, "setFixedMask"):
                box.enabled = False
                self.brainRegLabel.text = "Update PET4D: its registration panel has no mask option yet."
                return
            problem = self.brainMaskProblem()
            self.brainRegMaskCheck.enabled = self.brainRegDilationSpin.enabled = not problem
            self._brainRegSyncing = True
            try:
                if problem:
                    self.brainRegMaskCheck.checked = False
            finally:
                self._brainRegSyncing = False
            if hasattr(widget, "beforeRegister"):
                widget.beforeRegister = self._brainRegBeforeRegister     # the mask made when Register is pressed
            self._applyBrainReg()
        except Exception:
            logging.warning("Neuro: the brain registration box could not be shown", exc_info=True)

    def _brainRegBeforeRegister(self):
        """Register pressed in the panel: the brain mask made now when it is checked (FastSurfer labels, else the quick
        mask) and given to the panel; False (the run not started) when it could not be made."""
        widget = self._brainRegPanelWidget()
        if widget is None or not hasattr(widget, "setFixedMask"):
            return True
        if not self.brainRegMaskCheck.checked:
            widget.setFixedMask(None)
            return True
        qt.QSettings().setValue(SETTINGS_MASK_DILATION, f"{self.brainRegDilationSpin.value:g}")
        mask = self.registrationBrainMask(self.anatomy())
        if mask is None:
            return False
        widget.setFixedMask(mask)
        self._applyBrainReg()
        return True

    def _applyBrainReg(self):
        """The panel given the checked options: the mask when it is made already (else it is made when Register is
        pressed, _brainRegBeforeRegister), the early mean computed when needed."""
        widget = self._brainRegPanelWidget()
        if widget is None or not hasattr(widget, "setFixedMask"):
            return
        lines = []
        problem = self.brainMaskProblem()
        mask = None
        if self.brainRegMaskCheck.checked:
            qt.QSettings().setValue(SETTINGS_MASK_DILATION, f"{self.brainRegDilationSpin.value:g}")
            mask = self.cachedBrainMask(self.anatomy())
        widget.setFixedMask(mask)
        if mask is not None:
            lines.append(f"Register compares inside '{mask.GetName()}' ({self.brainMaskText(mask)}).")
        elif self.brainRegMaskCheck.checked:
            lines.append("The brain mask is made when Register is pressed (once per T1).")
        elif problem:
            lines.append(f"No brain mask: {problem}")
        else:
            lines.append("The whole T1 is compared.")
        sequence = self.sequence()
        node = self.node(EARLY_MEAN_ROLE)
        if self.brainRegEarlyCheck.checked and sequence is not None:
            try:
                node, title = self.earlyMeanVolume(sequence)
            except Exception as error:      # noqa: BLE001 - shown
                logging.exception("Neuro: the early frames mean failed")
                node, title = None, ""
                lines.append(f"The early frames mean failed: {error}")
            if node is not None:
                picked = widget.referenceSource() is node
                if not picked:
                    widget.addReferenceVolume(node, title)
                lines.append(f"Image registered: {title}.")
        elif node is not None and slicer.mrmlScene.IsNodePresent(node):
            self._dropEarlyReference(node)
        self.brainRegLabel.text = "\n".join(lines)

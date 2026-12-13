"""Editable list of the normalization's registration steps (Burak 2026-12-10), as on the Normalization page: Rigid
first, then Rigid + scale, Rigid + scale + skew, Affine, B-spline, SyN (ANTs), each optional, always in this order;
'Add step' adds the next one below the last, each row's list picks another, 'Remove last step' takes the last away.
Used by the Database Manager's header form (optionally 'Not specified')."""

import qt

from NeuroPETLib import normaldb

STEP_BSPLINE, STEP_SYN = "BSpline", "SyN"
STEP_ORDER = tuple(normaldb.LINEAR_STEPS) + (STEP_BSPLINE, STEP_SYN)
STEP_TITLES = dict(normaldb.LINEAR_STEP_TITLES, **{STEP_BSPLINE: "B-spline (iterative)", STEP_SYN: "SyN (ANTs)"})
DEFAULT_STEPS = ["Rigid", "Affine"]
# BRAINSFit has one linear step of its own: the chain's last linear step (scale counts as scale + skew)
BRAINSFIT_LINEAR = {"Rigid": "Rigid", "Scale": "ScaleSkewVersor3D", "ScaleSkew": "ScaleSkewVersor3D",
                    "Affine": "Affine"}


def ordered(steps):
    """The steps kept in their order (Rigid first, each once)."""
    out = ["Rigid"]
    for step in steps or []:
        if step in STEP_ORDER and STEP_ORDER.index(step) > STEP_ORDER.index(out[-1]):
            out.append(step)
    return out


def stepsOfNormalization(norm):
    """The step list of a database's normalization settings; None when none of linear / deformable / SyN is given."""
    norm = norm or {}
    if not norm.get("linear") and norm.get("deformable") is None and norm.get("syn") is None:
        return None
    try:
        linear = normaldb.linearChainSteps(norm.get("linear") or "Rigid")
    except ValueError:
        linear = ["Rigid"]
    return linear + ([STEP_BSPLINE] if norm.get("deformable") else []) + ([STEP_SYN] if norm.get("syn") else [])


def normalizationOfSteps(steps, engine=""):
    """{"linear", "deformable", "syn"} of a step list (None: not specified). A BRAINSFit database keeps BRAINSFit's
    linear step type and no SyN."""
    if steps is None:
        return {"linear": "", "deformable": None, "syn": None}
    linear = [s for s in steps if s in normaldb.LINEAR_STEPS]
    if engine == "brainsfit":
        return {"linear": BRAINSFIT_LINEAR[linear[-1] if linear else "Rigid"], "deformable": STEP_BSPLINE in steps,
                "syn": False}
    return {"linear": normaldb.linearChainKey(linear), "deformable": STEP_BSPLINE in steps, "syn": STEP_SYN in steps}


STEP_ROW_SPACING = 3


def fitStepRows(box, rows):
    """Give the box of the step rows the height of its rows (Burak 2026-12-10: the rows were squeezed together in the
    module panel, and the panel did not grow after a step was added or after the first registration)."""
    height = sum(max(row.sizeHint.height(), row.minimumSizeHint.height()) for row in rows)
    height += STEP_ROW_SPACING * max(0, len(rows) - 1)
    box.setFixedHeight(max(1, height))
    widget = box
    while widget is not None:
        widget.updateGeometry()
        widget = widget.parentWidget()


class StepListEditor:
    """The step rows with Add / Remove buttons in one widget (.widget). optional: a 'Specify the steps' check above
    (off: not specified). onChanged(), when set, is called after every change."""

    def __init__(self, optional=False, steps=None):
        self.widget = qt.QWidget()
        layout = qt.QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        self.specifyCheck = None
        if optional:
            self.specifyCheck = qt.QCheckBox("Specify the steps")
            self.specifyCheck.toolTip = "Off: not specified (the workflows' defaults; the first subject added sets it)"
            layout.addWidget(self.specifyCheck)
            self.specifyCheck.connect("toggled(bool)", lambda on: self._refresh())
        self._rowsBox = qt.QWidget()
        self._rowsLayout = qt.QVBoxLayout(self._rowsBox)
        self._rowsLayout.setContentsMargins(0, 0, 0, 0)
        self._rowsLayout.setSpacing(STEP_ROW_SPACING)
        layout.addWidget(self._rowsBox)
        buttons = qt.QHBoxLayout()
        self.addButton = qt.QPushButton("Add step")
        self.addButton.toolTip = ("Add the next step below the last one (Rigid + scale, Rigid + scale + skew, Affine, "
                                  "B-spline, SyN; pick another in its list). SyN (ANTs) needs ANTsPy, offered for "
                                  "install on first use.")
        self.removeButton = qt.QPushButton("Remove last step")
        buttons.addWidget(self.addButton)
        buttons.addWidget(self.removeButton)
        layout.addLayout(buttons)
        self.addButton.connect("clicked()", self._onAdd)
        self.removeButton.connect("clicked()", self._onRemove)
        self._rows = []
        self.onChanged = None
        self.steps = ordered(steps or DEFAULT_STEPS)
        self._refresh()

    # --- public ---------------------------------------------------------------------------------------------
    def specified(self):
        return self.specifyCheck is None or bool(self.specifyCheck.checked)

    def value(self):
        """The step list, or None when not specified."""
        return list(self.steps) if self.specified() else None

    def setValue(self, steps):
        """Show a step list (None: not specified, the default list shown greyed)."""
        if self.specifyCheck is not None:
            self.specifyCheck.blockSignals(True)
            self.specifyCheck.checked = steps is not None
            self.specifyCheck.blockSignals(False)
        self.steps = ordered(steps if steps is not None else DEFAULT_STEPS)
        self._refresh(notify=False)

    def setEnabled(self, enabled):
        self.widget.enabled = enabled

    # --- rows -----------------------------------------------------------------------------------------------
    def _refresh(self, notify=True):
        for row in self._rows:
            row.setParent(None)
            row.deleteLater()
        self._rows = []
        steps = self.steps
        active = self.specified()
        for index, step in enumerate(steps):
            row = qt.QWidget()
            rowLayout = qt.QHBoxLayout(row)
            rowLayout.setContentsMargins(0, 0, 0, 0)
            rowLayout.addWidget(qt.QLabel(f"{index + 1}."))
            combo = qt.QComboBox()
            if index == 0:
                choices = ["Rigid"]
            else:
                low = STEP_ORDER.index(steps[index - 1])
                high = STEP_ORDER.index(steps[index + 1]) if index + 1 < len(steps) else len(STEP_ORDER)
                choices = list(STEP_ORDER[low + 1:high])
            for choice in choices:
                combo.addItem(STEP_TITLES[choice], choice)
            combo.setCurrentIndex(max(0, combo.findData(step)))
            combo.enabled = active and len(choices) > 1
            combo.connect("currentIndexChanged(int)", lambda i, n=index, c=combo: self._onPicked(n, c))
            rowLayout.addWidget(combo, 1)
            self._rowsLayout.addWidget(row)
            self._rows.append(row)
        fitStepRows(self._rowsBox, self._rows)
        last = steps[-1] if steps else "Rigid"
        self.addButton.enabled = active and STEP_ORDER.index(last) < len(STEP_ORDER) - 1
        self.removeButton.enabled = active and len(steps) > 1
        if notify and self.onChanged is not None:
            self.onChanged()

    def _set(self, steps):
        self.steps = ordered(steps)
        self._refresh()

    def _onPicked(self, index, combo):
        step = combo.currentData
        if not step or index >= len(self.steps) or self.steps[index] == step:
            return
        steps = list(self.steps)
        steps[index] = step
        qt.QTimer.singleShot(0, lambda: self._set(steps))      # not while the combo's signal runs

    def _onAdd(self):
        position = STEP_ORDER.index(self.steps[-1] if self.steps else "Rigid")
        if position + 1 < len(STEP_ORDER):
            self._set(self.steps + [STEP_ORDER[position + 1]])

    def _onRemove(self):
        if len(self.steps) > 1:
            self._set(self.steps[:-1])

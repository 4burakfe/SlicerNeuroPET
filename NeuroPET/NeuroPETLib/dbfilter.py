"""
Filters of a normal database table (Burak 2026-12-13): radiopharmaceutical, registration (the normalization's last
step), reference region, the least subject count and a name text. Used by the database picker of the Neuro workflows
(Normalization page) and the Neuro PET Database Manager's table. The rows are normaldb.summary() dicts; filtering
hides table rows (row indices stay those of the database list).
"""

import qt

from . import normaldb


class DatabaseFilterBar:
    """A row of filter widgets (.widget). changed() is called after any filter changes."""

    def __init__(self, changed=None):
        self.changed = changed
        self.widget = qt.QWidget()
        # two rows of narrow widgets, so the module panel is not widened (Burak 2026-12-13): the combos shrink to a
        # few characters (the full value is in the tooltip and the drop-down)
        self.widget.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        grid = qt.QGridLayout(self.widget)
        grid.setContentsMargins(0, 0, 0, 0)
        self.combos = {}
        for column, (key, title) in enumerate(normaldb.FILTER_KEYS):
            combo = qt.QComboBox()
            combo.toolTip = f"Show only the databases of this {title.lower()}"
            combo.addItem(f"{title}: all", normaldb.FILTER_ALL)
            combo.sizeAdjustPolicy = qt.QComboBox.AdjustToMinimumContentsLengthWithIcon
            combo.minimumContentsLength = 6
            combo.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
            combo.connect("currentIndexChanged(int)", lambda i, c=combo: self._comboChanged(c))
            grid.addWidget(combo, 0, column)
            self.combos[key] = combo
        row = qt.QHBoxLayout()
        grid.addLayout(row, 1, 0, 1, len(normaldb.FILTER_KEYS))
        layout = row
        self.minSubjects = qt.QSpinBox()
        self.minSubjects.setRange(0, 100000)
        self.minSubjects.prefix = "n ≥ "
        self.minSubjects.toolTip = "Show only the databases with at least this many subjects"
        self.minSubjects.connect("valueChanged(int)", lambda v: self._changed())
        layout.addWidget(self.minSubjects)
        self.minSubjects.setSizePolicy(qt.QSizePolicy.Fixed, qt.QSizePolicy.Fixed)
        self.nameEdit = qt.QLineEdit()
        self.nameEdit.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.nameEdit.placeholderText = "Name contains..."
        self.nameEdit.toolTip = "Show only the databases whose name contains this text"
        self.nameEdit.connect("textChanged(QString)", lambda t: self._changed())
        layout.addWidget(self.nameEdit, 1)
        self.clearButton = qt.QToolButton()
        self.clearButton.text = "Clear"
        self.clearButton.toolTip = "Show all databases"
        self.clearButton.connect("clicked()", self.clear)
        layout.addWidget(self.clearButton)
        self._updating = False

    def _comboChanged(self, combo):
        combo.toolTip = combo.currentText
        self._changed()

    def _changed(self):
        if not self._updating and self.changed is not None:
            self.changed()

    def setSummaries(self, summaries):
        """Fill the filter choices from the rows (the value picked is kept, also when no row has it now)."""
        self._updating = True
        try:
            for key, title in normaldb.FILTER_KEYS:
                combo = self.combos[key]
                current = combo.currentData or normaldb.FILTER_ALL
                values = normaldb.filterChoices(summaries, key)
                if current and current not in values:
                    values.append(current)
                combo.blockSignals(True)
                combo.clear()
                combo.addItem(f"{title}: all", normaldb.FILTER_ALL)
                for value in values:
                    combo.addItem(value, value)
                combo.setCurrentIndex(max(0, combo.findData(current)))
                combo.toolTip = combo.currentText
                combo.blockSignals(False)
        finally:
            self._updating = False

    def filters(self):
        return {key: (combo.currentData or normaldb.FILTER_ALL) for key, combo in self.combos.items()}

    def active(self):
        return (any(self.filters().values()) or self.minSubjects.value > 0
                or bool(self.nameEdit.text.strip()))

    def matches(self, summary):
        return normaldb.matchesFilters(summary, self.filters(), self.minSubjects.value, self.nameEdit.text)

    def apply(self, table, summaries, firstRow=0):
        """Hide the rows of table (from firstRow on, one per summary) that do not pass; returns the shown count."""
        shown = 0
        for index, summary in enumerate(summaries):
            visible = self.matches(summary)
            table.setRowHidden(firstRow + index, not visible)
            shown += int(visible)
        return shown

    def clear(self):
        self._updating = True
        try:
            for combo in self.combos.values():
                combo.setCurrentIndex(0)
            self.minSubjects.value = 0
            self.nameEdit.text = ""
        finally:
            self._updating = False
        self._changed()

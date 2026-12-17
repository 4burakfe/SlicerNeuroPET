"""
Review: the layouts, the second monitor, entering and leaving the review views, outlines.

Part of the Static Neuro PET/SPECT module (StaticNeuroPET.py): the methods of ReviewLayoutMixin, mixed into
StaticNeuroPETWidget there.
"""

import logging

import qt
import slicer
import vtk

from NeuroPETLib import neuroreview as nr, peel, ssp

from StaticNeuroPETLib.constants import (MONITOR2_PLACE_DELAY_MS, NO_SCORE_NOTE, REVIEW_OUTLINE_THICKNESS,
                                         SSP_SETUP_DELAY_MS, STEP_REVIEW)
from StaticNeuroPETLib.helpers import _mainViewportAttributes, _showOnSecondScreen


def registerReviewLayouts():
    """The review layouts made known to Slicer with their default views (at startup: a scene saved in one of them
    opens its views; the review updates them to its settings when it is shown)."""
    layoutManager = slicer.app.layoutManager()
    if layoutManager is None:
        return
    layoutNode = layoutManager.layoutLogic().GetLayoutNode()
    attributes = None
    for layoutId in nr.LAYOUT_IDS:
        if layoutNode.IsLayoutDescription(layoutId):
            continue
        if attributes is None:
            attributes = _mainViewportAttributes()
        layoutNode.AddLayoutDescription(layoutId, nr.layoutXml(layoutId, attributes, True, nr.tableByDefault(layoutId),
                                                               False))


class ReviewLayoutMixin:
    """The review layout methods of StaticNeuroPETWidget."""

    # layout and views
    def _reviewLayout(self):
        return self.layoutCombo.currentData if hasattr(self, "layoutCombo") else nr.LAYOUT_SINGLE

    def _onLayoutPicked(self):
        if getattr(self, "current", None) == STEP_REVIEW and self.node("Segmentation") is not None:
            self._enterReviewViews()

    def _registerReviewLayouts(self, layoutManager):
        """The review layouts in Slicer (a description updated only when that layout is not on screen)."""
        layoutNode = layoutManager.layoutLogic().GetLayoutNode()
        attributes = _mainViewportAttributes()
        medial = self._sspMedial()
        self._peelGridShown = self._peelGrid()
        mrRow = self._mrRowShown()
        for layoutId in nr.LAYOUT_IDS:
            description = nr.layoutXml(layoutId, attributes, medial, self._tableFor(layoutId), self._peelGridShown,
                                       mrRow)
            if not layoutNode.IsLayoutDescription(layoutId):
                layoutNode.AddLayoutDescription(layoutId, description)
            elif layoutNode.GetLayoutDescription(layoutId) != description:
                if layoutManager.layout == layoutId:      # with or without the medial views: left and built again
                    layoutManager.setLayout(self._reviewPreviousLayout
                                            or slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
                    slicer.app.processEvents()
                layoutNode.SetLayoutDescription(layoutId, description)

    def _tableFor(self, layoutId):
        """Whether layoutId shows the region table: as the Table button left it, else the setting."""
        shown = getattr(self, "_tableShown", None) or {}
        if layoutId in shown:
            return shown[layoutId]
        return nr.tableByDefault(layoutId, self.tableDefaultCheck.checked if hasattr(self, "tableDefaultCheck")
                                 else True)

    def _peelGrid(self):
        """Whether the unfolded brain's maps are shown 2 x 2: the wide (front-back poles) maps."""
        combo = getattr(self, "peelCenterCombo", None)
        return combo is not None and combo.currentData in peel.WIDE_MAPS

    def _onPeelCenter(self):
        """Another unfolded map: the layout built again when its maps go between a row of 4 and 2 x 2."""
        changed = self._peelGrid() != getattr(self, "_peelGridShown", None)
        layoutManager = slicer.app.layoutManager()
        if (changed and layoutManager is not None and layoutManager.layout in nr.PEEL_LAYOUTS
                and getattr(self, "current", None) == STEP_REVIEW and getattr(self, "_reviewViewsShown", False)):
            self._enterReviewViews()
        else:
            self._updatePeel(fit=True)

    def _toggleTable(self):
        """The toolbar's Table button: the region table of the layout on screen shown / hidden."""
        layoutManager = slicer.app.layoutManager()
        if layoutManager is None or layoutManager.layout not in nr.LAYOUT_IDS:
            return
        layoutId = layoutManager.layout
        shown = getattr(self, "_tableShown", None)
        if shown is None:
            shown = self._tableShown = {}
        shown[layoutId] = not self._tableFor(layoutId)
        self._enterReviewViews()

    def _onTableDefault(self):
        self._tableShown = {}
        layoutManager = slicer.app.layoutManager()
        if (getattr(self, "current", None) == STEP_REVIEW and getattr(self, "_reviewViewsShown", False)
                and layoutManager is not None and layoutManager.layout in nr.LAYOUT_IDS):
            self._enterReviewViews()

    def _sspMedial(self):
        """Whether the 3D-SSP has the medial views (the regions with sides, R / L): the layouts' 2 x 4 views, else
        2 x 3."""
        data = (self.reviewResult or {}).get("ssp")
        return ssp.hasMedial(data["surface"]) if data else True

    def _enterReviewViews(self):
        if self.reviewVolume() is None:
            return
        layoutManager = slicer.app.layoutManager()
        if layoutManager is None:
            return
        self._registerReviewLayouts(layoutManager)
        self._reviewViewsShown = True
        wanted = self._reviewLayout()
        if layoutManager.layout != wanted:
            if layoutManager.layout not in nr.LAYOUT_IDS:
                self._reviewPreviousLayout = layoutManager.layout
            layoutManager.setLayout(wanted)
            slicer.app.processEvents()
        if self.reviewResult is None:
            self._initPetWindow()
        self._assignReviewViews(fit=True)
        self._showTable()
        self._hoverNames(True)
        self._watchLayout(True)
        if wanted in nr.DUAL_LAYOUTS:
            qt.QTimer.singleShot(MONITOR2_PLACE_DELAY_MS, self._placeMonitor2)
        else:       # once the new views are drawn: their cameras and planes again
            qt.QTimer.singleShot(SSP_SETUP_DELAY_MS, self._setupSspViewsIfShown)

    def _setupSspViewsIfShown(self):
        """The delayed set-up of the 3D-SSP views, unless the review views were left meanwhile (it would put the
        camera, mouse and slice observers back after _exitReviewViews took them off)."""
        if getattr(self, "_reviewViewsShown", False):
            self._setupSspViews(fit=True)

    def _monitor2Window(self):
        """The floating window of the 3D-SSP views (dual monitor layout); None when docked or not shown."""
        candidates = [widget.window() for widget, _ in self._sspViewNodes().values()][:1]
        candidates += [w for w in qt.QApplication.topLevelWidgets() if w.windowTitle == nr.MONITOR2_TITLE]
        for window in candidates:
            if window is None or window.inherits("QMainWindow"):
                continue
            if window.inherits("QDockWidget") and not getattr(window, "floating", True):
                continue        # docked into the main window by the user: left there
            return window
        return None

    def _placeMonitor2(self):
        layoutManager = slicer.app.layoutManager()
        if (layoutManager is None or layoutManager.layout not in nr.DUAL_LAYOUTS
                or not getattr(self, "_reviewViewsShown", False)):
            return
        try:
            window = self._monitor2Window()
            if window is not None:
                _showOnSecondScreen(window)
                qt.QTimer.singleShot(3 * MONITOR2_PLACE_DELAY_MS, self._afterMonitor2Placed)
        except Exception:
            logging.exception("Static Neuro: could not place the 3D-SSP window; drag it to the second screen")

    def _afterMonitor2Placed(self):
        """The views of the second screen with their new sizes: the 3D-SSP set up again, the unfolded maps fitted."""
        self._setupSspViewsIfShown()
        if getattr(self, "_reviewViewsShown", False) and self._peelViewWidgets():
            self._equalPeelColumns()        # (the unfolded brain layouts only) then fitted
            qt.QTimer.singleShot(50, self._fitPeelViews)

    def _watchLayout(self, enable):
        """Observe the layout node: after a view is maximized (double click) and restored, Slicer builds the layout
        again; the review's view settings (no title bars, the embedded region table and its width, the 3D-SSP views,
        the legends) are then applied again."""
        old = getattr(self, "_layoutObserver", None)
        if old is not None:
            try:
                old[0].RemoveObserver(old[1])
            except Exception:
                pass
        self._layoutObserver = None
        layoutManager = slicer.app.layoutManager()
        if not enable or layoutManager is None:
            return
        layoutNode = layoutManager.layoutLogic().GetLayoutNode()
        tag = layoutNode.AddObserver(vtk.vtkCommand.ModifiedEvent, lambda caller, event: self._onLayoutModified())
        self._layoutObserver = (layoutNode, tag)

    def _onLayoutModified(self):
        if getattr(self, "_layoutRefreshPending", False):
            return
        self._layoutRefreshPending = True
        qt.QTimer.singleShot(200, self._afterLayoutModified)

    def _afterLayoutModified(self):
        self._layoutRefreshPending = False
        layoutManager = slicer.app.layoutManager()
        if (getattr(self, "current", None) != STEP_REVIEW or layoutManager is None
                or layoutManager.layout not in nr.LAYOUT_IDS):
            return
        try:
            self._assignReviewViews()
            self._showTable()
            self._watchMouse(True)
            if layoutManager.layout in nr.PEEL_LAYOUTS:
                qt.QTimer.singleShot(100, self._equalPeelColumns)
        except Exception:
            logging.exception("Static Neuro: could not restore the review views")

    def _exitReviewViews(self):
        self._reviewViewsShown = False
        self._watchLayout(False)
        self._watchCutSlices(False)
        self._watchPeelWheel(False)
        self._watchMouse(False)
        self._dropSspOutlines()
        self._hoverNames(False)
        self._endFlash()
        self._syncCameras(False)
        self._noScoreNote(False)
        self._showRowLabels(False)
        self._restoreSegmentationDisplay()
        layoutManager = slicer.app.layoutManager()
        if layoutManager is not None and layoutManager.layout in nr.LAYOUT_IDS:
            # four-up when the review opened in its layout already (a scene saved in the review)
            layoutManager.setLayout(self._reviewPreviousLayout if self._reviewPreviousLayout is not None
                                    else slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
        self._reviewPreviousLayout = None

    def _mrRowShown(self):
        """Whether the slice layouts have the MR row on top (FastSurfer regions: the patient's T1, Burak 2026-12-17)."""
        return self._mrRowVolume() is not None

    def _reviewSliceWidgets(self):
        layoutManager = slicer.app.layoutManager()
        out = []
        for row in nr.sliceRowKeys(self._mrRowShown()):
            for orientation, _ in nr.ORIENTATIONS:
                widget = layoutManager.sliceWidget(nr.sliceViewName(row, orientation)) if layoutManager else None
                if widget is not None:
                    out.append((row, widget))
        return out

    def _assignReviewViews(self, fit=False):
        layoutManager = slicer.app.layoutManager()
        if layoutManager is None or layoutManager.layout not in nr.LAYOUT_IDS:
            return
        if self._mrRowShown():
            self._ensureAnatomyWindow(self._anatomyWindowVolume())
        layers = self._reviewLayers()
        sliceViews, mrViews = [], []
        for row, widget in self._reviewSliceWidgets():
            composite = widget.mrmlSliceCompositeNode()
            composite.SetLinkedControl(False)
            background, foreground, opacity = layers(row)
            composite.SetBackgroundVolumeID(background.GetID() if background is not None else None)
            composite.SetForegroundVolumeID(foreground.GetID() if foreground is not None else None)
            composite.SetForegroundOpacity(opacity)
            composite.SetLabelVolumeID(None)
            composite.SetLinkedControl(True)        # all the review's slice views linked
            widget.sliceController().setVisible(False)
            (mrViews if row == nr.MR_ROW else sliceViews).append(widget.mrmlSliceNode().GetID())
            if fit:
                widget.sliceLogic().FitSliceToAll()
        self._outlineSegmentation(sliceViews, mrViews)
        rainbow = getattr(self, "rainbowPetNode", None)
        self._noScoreNote(rainbow is not None and any(node is rainbow for node in layers(nr.SCORE_ROW)[:2]))
        self._showRowLabels(True)
        self._setupSspViews(fit)
        self._setupPeelViews(fit)
        self._updateLegends()

    def _rowTitles(self):
        """{row: what its slices show} (the labels in their upper left corners, Burak 2026-12-17): the MR, the image
        (PET / SPECT, the parametric map: BPnd ...; '/ MR' over the fusion image), the scores (or the image in
        rainbow colors without them)."""
        image = self._petRowTitle()
        score = self.scoreNode is not None and slicer.mrmlScene.IsNodePresent(self.scoreNode)
        fused = self._fusionVolume() is not None
        return {nr.MR_ROW: "MR",
                nr.PET_ROW: image + (" / MR" if fused else ""),
                nr.SCORE_ROW: (f"{self._scoreKind()} score" if score else f"{image} (rainbow)")}

    def _showRowLabels(self, shown):
        """A label in the upper left corner of each review slice view: what its row shows (shown), or none."""
        labels = getattr(self, "_rowLabelWidgets", None)
        if labels is None:
            labels = self._rowLabelWidgets = {}
        titles = self._rowTitles() if shown else {}
        wanted = set()
        for row, widget in (self._reviewSliceWidgets() if shown else []):
            try:
                view = widget.sliceView()
                key = widget.mrmlSliceNode().GetLayoutName()
                label = labels.get(key)
                if label is not None:
                    try:
                        if label.parent() is not view:
                            label.setParent(view)
                    except Exception:       # deleted with its view
                        label = None
                if label is None:
                    label = qt.QLabel(view)
                    label.setStyleSheet("QLabel { color: white; background-color: rgba(0, 0, 0, 140); "
                                        "padding: 1px 4px; border-radius: 3px; font-weight: bold; }")
                    label.setAttribute(qt.Qt.WA_TransparentForMouseEvents)
                    labels[key] = label
                label.text = titles.get(row, row)
                label.adjustSize()
                label.move(6, 4)
                label.show()
                label.raise_()
                wanted.add(key)
            except Exception:
                logging.debug("Static Neuro: no row label", exc_info=True)
        for key, label in list(labels.items()):
            if key in wanted:
                continue
            try:
                label.hide()
            except Exception:
                labels.pop(key, None)

    def _noScoreNote(self, shown):
        """NO_SCORE_NOTE in the lower left corner of the score slices (shown), or taken off."""
        for row, widget in self._reviewSliceWidgets():
            if row != nr.SCORE_ROW:
                continue
            try:
                view = widget.sliceView()
                view.cornerAnnotation().SetText(0, NO_SCORE_NOTE if shown else "")
                view.scheduleRender()
            except Exception:
                logging.warning("Static Neuro: could not write the score slices' note", exc_info=True)

    def _reviewLayers(self):
        """A function row -> (background, foreground, opacity) of the review's slice views of that row."""
        pet = self.reviewVolume()
        anatomy = self._fusionVolume()
        score = self.scoreNode if self.scoreNode is not None and slicer.mrmlScene.IsNodePresent(self.scoreNode) \
            else None
        colored = self._scoreColorsNode() if score is not None else None
        greyPet = []        # made once, when a row needs it
        rainbow = self._rainbowPet() if score is None and pet is not None else None
        mr = self._mrRowVolume()

        def layers(row):
            if row == nr.MR_ROW:        # the patient's MR alone (FastSurfer regions)
                return mr, None, 0.0
            if row == nr.SCORE_ROW and rainbow is not None:      # no scores: the image in rainbow colors
                if anatomy is not None:
                    return anatomy, rainbow, float(self.scoreOpacity.value)
                return rainbow, None, 0.0
            top = pet if row == nr.PET_ROW else score
            rowColored = colored if row == nr.SCORE_ROW else None
            if rowColored is not None and anatomy is not None:     # the colored PET over the fusion image
                return anatomy, rowColored, float(self.scoreOpacity.value)
            if rowColored is not None:   # the colored PET; the scores on top, invisible (data probe, legend)
                return rowColored, score, 0.0
            if anatomy is not None:
                return anatomy, top, float((self.fusionOpacity if row == nr.PET_ROW else self.scoreOpacity).value)
            if row == nr.SCORE_ROW and self.scoreBackgroundCombo.currentData == "pet" and score is not None:
                if not greyPet:
                    greyPet.append(self._greyPet())
                return greyPet[0], score, 1.0     # the scores over the PET in grey
            return top, None, 0.0
        return layers

    def _applyReviewOpacities(self):
        """An opacity slider moved: only the opacity of the review's slice views changes (the volumes, the 3D-SSP
        views and the legends stay); the whole assignment when a view does not show what it should."""
        for (row, _), widget in self._peelViewWidgets().items():
            if row == nr.FUSION_ROW:
                widget.mrmlSliceCompositeNode().SetForegroundOpacity(float(self.fusionOpacity.value))
        for widget in self._peelSliceWidgets().values():
            composite = widget.mrmlSliceCompositeNode()
            if composite.GetForegroundVolumeID():
                composite.SetForegroundOpacity(float(self.fusionOpacity.value))
        layoutManager = slicer.app.layoutManager()
        if layoutManager is None or layoutManager.layout not in nr.LAYOUT_IDS:
            return
        layers = self._reviewLayers()
        updates = []
        for row, widget in self._reviewSliceWidgets():
            composite = widget.mrmlSliceCompositeNode()
            background, foreground, opacity = layers(row)
            if (composite.GetBackgroundVolumeID() != (background.GetID() if background is not None else None) or
                    composite.GetForegroundVolumeID() != (foreground.GetID() if foreground is not None else None)):
                self._assignReviewViews()
                return
            updates.append((composite, opacity))
        for composite, opacity in updates:
            if abs(composite.GetForegroundOpacity() - opacity) > 1e-9:
                linked = composite.GetLinkedControl()
                composite.SetLinkedControl(False)
                composite.SetForegroundOpacity(opacity)
                composite.SetLinkedControl(linked)

    def _outlineSegmentation(self, viewIds, mrViewIds=()):
        """The regions as outlines (no fill, REVIEW_OUTLINE_THICKNESS px) on the PET and the score slices (outline
        check box, default off) and on the MR slices (MR outline check box, default on; Burak 2026-12-17); the earlier
        display restored on leaving."""
        segmentation = self.node("Segmentation")
        display = segmentation.GetDisplayNode() if segmentation is not None else None
        if display is None or not (viewIds or mrViewIds):
            return
        if self._segmentationDisplay is None or self._segmentationDisplay[0] is not display:
            self._restoreSegmentationDisplay()
            self._segmentationDisplay = (display, [display.GetNthViewNodeID(i) for i in
                                                   range(display.GetNumberOfViewNodeIDs())],
                                         display.GetVisibility2DFill(), display.GetVisibility2DOutline(),
                                         display.GetSliceIntersectionThickness()
                                         if hasattr(display, "GetSliceIntersectionThickness") else None)
        self._outlineViewIds = list(viewIds)
        self._outlineMrViewIds = list(mrViewIds)
        wasModifying = display.StartModify()
        display.SetVisibility(True)
        display.SetVisibility2DFill(False)
        display.SetVisibility2DOutline(True)
        if hasattr(display, "SetSliceIntersectionThickness"):
            display.SetSliceIntersectionThickness(REVIEW_OUTLINE_THICKNESS)
        self._showOutlines(display, self._flash is not None)
        display.EndModify(wasModifying)

    def _showOutlines(self, display, force=False):
        """The region outlines in the review's slice views as their check boxes say (force: in all of them, a region
        clicked in the table), or in none (hidden: out of the views, not fill and outline both off, which Slicer's
        slice controller warns about at every update)."""
        viewIds = []
        if force or self.outlineCheck.checked:
            viewIds += getattr(self, "_outlineViewIds", None) or []
        mrCheck = getattr(self, "outlineMrCheck", None)
        if force or (mrCheck is not None and mrCheck.checked):
            viewIds += getattr(self, "_outlineMrViewIds", None) or []
        self._setViewNodeIds(display, viewIds or ["vtkMRMLViewNodeNone"])

    def _restoreSegmentationDisplay(self):
        saved, self._segmentationDisplay = self._segmentationDisplay, None
        if saved is None:
            return
        display, viewIds, fill, outline, thickness = saved
        if not slicer.mrmlScene.IsNodePresent(display):
            return
        display.RemoveAllViewNodeIDs()
        for viewId in viewIds:
            display.AddViewNodeID(viewId)
        display.SetVisibility2DFill(fill)
        display.SetVisibility2DOutline(outline)
        if thickness is not None and hasattr(display, "SetSliceIntersectionThickness"):
            display.SetSliceIntersectionThickness(thickness)

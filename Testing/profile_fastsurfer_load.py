"""
Where the time goes when the FastSurfer regions are loaded (developer tool, Burak 2026-12-16). In Slicer, on the
Regions step of the Dynamic (or Static) Neuro workflow, once FastSurfer has run on the T1 (its labels in the scene),
paste into the Python console:

    exec(open(r"C:\\Users\\gs_bu\\Documents\\GitHub\\SlicerNeuroPET\\Testing\\profile_fastsurfer_load.py").read())

It loads the FastSurfer regions again (as the "Make FastSurfer regions" button, without moving on) under the Python
profiler, then times the event processing and the rendering that follow, and prints the slowest calls.
"""

import cProfile
import io
import pstats
import time

import slicer


def _workflowWidget():
    current = slicer.util.selectedModule()
    for name in ((current + "Widget") if current else "", "DynamicNeuroPETWidget", "StaticNeuroPETWidget"):
        widget = getattr(slicer.modules, name, None) if name else None
        if widget is not None and hasattr(widget, "onLoadFastSurferRegions"):
            return widget
    raise RuntimeError("Open the Dynamic or Static Neuro workflow first.")


def profileFastSurferLoad(rows=35):
    widget = _workflowWidget()
    t1 = widget._regionAnatomy()
    if widget._fastSurferLabels(t1) is None:
        raise RuntimeError("Run FastSurfer once first (its labels must be in the scene; only the loading is timed).")
    profiler = cProfile.Profile()
    start = time.perf_counter()
    profiler.enable()
    segmentation = widget.onLoadFastSurferRegions(moveOn=False)
    profiler.disable()
    loaded = time.perf_counter()
    slicer.app.processEvents()
    events = time.perf_counter()
    slicer.util.forceRenderAllViews()
    slicer.app.processEvents()
    rendered = time.perf_counter()
    count = segmentation.GetSegmentation().GetNumberOfSegments() if segmentation is not None else 0
    layers = segmentation.GetSegmentation().GetNumberOfLayers() if segmentation is not None else 0
    print(f"FastSurfer regions: {count} segments in {layers} labelmap layer(s)")
    print(f"  load (Python call): {loaded - start:6.1f} s")
    print(f"  pending events:     {events - loaded:6.1f} s")
    print(f"  render + events:    {rendered - events:6.1f} s")
    for sort in ("cumulative", "tottime"):
        stream = io.StringIO()
        pstats.Stats(profiler, stream=stream).sort_stats(sort).print_stats(rows)
        text = stream.getvalue()
        print(f"\n--- slowest by {sort} ---")
        print(text[text.find("ncalls"):] if "ncalls" in text else text)


profileFastSurferLoad()

"""
Memory check for Slicer (developer tool, Burak 2026-12-16): run in Slicer's Python console AFTER File > Close Scene,

    exec(open(r"C:\\Users\\gs_bu\\Documents\\GitHub\\SlicerNeuroPET\\Testing\\memcheck_slicer.py").read())

It prints the process memory before and after a garbage collection, then what Python still holds although the scene is
empty: large numpy arrays and VTK data (MRML nodes no longer in the scene, image / poly data) reachable from the
scripted module widgets and logics (PET4D, NeuroPET, DeepNeuroSeg, ...) and from the globals of their packages, with
the attribute path to each. Whatever it lists is a leak to fix; when it lists nothing but the memory stays high, the
memory was freed to Python / the C heap but not given back to Windows (it is reused by the next patient).
"""

import gc
import sys

import numpy as np
import slicer
import vtk

LIMIT_MB = 2.0          # smaller arrays / data not listed
MAX_DEPTH = 7
PACKAGES = ("NeuroPETLib", "NeuroWorkflowLib", "StaticNeuroPETLib", "DICOMGatedDynamicPETLib", "DeepNeuroSegLib",
            "DynamicNeuroPET", "StaticNeuroPET", "NeuroPETDatabaseManager", "DynamicPET", "DICOMGatedDynamicPET",
            "DeepNeuroSeg", "GatedDynamicPETSettings")


def _memoryMb():
    """(working set MB, private bytes MB) on Windows; (RSS MB, None) elsewhere."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
        return counters.WorkingSetSize / 2 ** 20, counters.PrivateUsage / 2 ** 20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, None


def _vtkMb(obj):
    try:
        if isinstance(obj, vtk.vtkDataObject):
            return obj.GetActualMemorySize() / 1024.0
        if isinstance(obj, slicer.vtkMRMLVolumeNode) and obj.GetImageData() is not None:
            return obj.GetImageData().GetActualMemorySize() / 1024.0
        if isinstance(obj, slicer.vtkMRMLModelNode) and obj.GetPolyData() is not None:
            return obj.GetPolyData().GetActualMemorySize() / 1024.0
        if isinstance(obj, slicer.vtkMRMLSequenceNode):
            total = 0.0
            for n in range(obj.GetNumberOfDataNodes()):
                node = obj.GetNthDataNode(n)
                total += _vtkMb(node) or 0.0
            return total
    except Exception:       # noqa: BLE001
        return None
    return None


def _children(obj):
    """(label, child) pairs of a Python object worth following."""
    if isinstance(obj, dict):
        for key, value in list(obj.items()):
            yield f"[{key!r}]"[:60], value
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for index, value in enumerate(list(obj)):
            yield f"[{index}]", value
    else:
        attributes = getattr(obj, "__dict__", None)
        if isinstance(attributes, dict):
            for key, value in list(attributes.items()):
                yield "." + key, value


def _walk(root, path, found, seen, depth=0):
    if id(root) in seen or depth > MAX_DEPTH:
        return
    seen.add(id(root))
    if isinstance(root, np.ndarray):
        if root.nbytes >= LIMIT_MB * 2 ** 20:
            found.append((root.nbytes / 2 ** 20, path, f"numpy {root.shape} {root.dtype}"
                          + (" (view)" if root.base is not None else "")))
        return
    if isinstance(root, vtk.vtkObject):
        if isinstance(root, slicer.vtkMRMLNode):
            inScene = slicer.mrmlScene.IsNodePresent(root)
            size = _vtkMb(root)
            if not inScene:
                found.append((size or 0.0, path, f"{root.GetClassName()} '{root.GetName()}' NOT in the scene"))
            return
        size = _vtkMb(root)
        if size is not None and size >= LIMIT_MB:
            found.append((size, path, root.GetClassName()))
        return
    if isinstance(root, (str, bytes, int, float, bool, type(None))):
        return
    module = type(root).__module__ or ""
    if module.startswith(("qt", "PythonQt", "ctk")) and not hasattr(root, "__dict__"):
        return
    for label, child in _children(root):
        _walk(child, path + label, found, seen, depth + 1)


def memcheck():
    before = _memoryMb()
    collected = gc.collect()
    after = _memoryMb()
    print(f"Memory (working set / private MB): {before[0]:.0f} / {before[1] or 0:.0f} -> after gc.collect() "
          f"({collected} objects): {after[0]:.0f} / {after[1] or 0:.0f}")
    print(f"Nodes in the scene: {slicer.mrmlScene.GetNumberOfNodes()}")
    roots = []
    for name in dir(slicer.modules):
        if name.endswith("Widget") or name.endswith("Logic"):
            try:
                roots.append((f"slicer.modules.{name}", getattr(slicer.modules, name)))
            except Exception:       # noqa: BLE001
                pass
    for name, module in list(sys.modules.items()):
        if module is not None and name.split(".")[0] in PACKAGES:
            roots.append((name, {k: v for k, v in vars(module).items() if not k.startswith("__")}))
    found, seen = [], set()
    for path, root in roots:
        try:
            _walk(root, path, found, seen)
        except Exception as error:      # noqa: BLE001
            print(f"  (could not walk {path}: {error})")
    found.sort(key=lambda row: -row[0])
    total = sum(size for size, _, _ in found)
    print(f"Held by Python although the scene is closed: {len(found)} items, {total:.0f} MB")
    for size, path, what in found[:60]:
        print(f"  {size:8.1f} MB  {what}  <- {path}")
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        try:
            if torch.cuda.is_available():
                print(f"PyTorch CUDA: allocated {torch.cuda.memory_allocated() / 2 ** 20:.0f} MB, reserved "
                      f"{torch.cuda.memory_reserved() / 2 ** 20:.0f} MB (GPU memory, not system RAM)")
        except Exception:       # noqa: BLE001
            pass
        print("PyTorch is loaded: its libraries and CPU allocator take a few hundred MB that stay until Slicer exits.")


memcheck()

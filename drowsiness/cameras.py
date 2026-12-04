"""Pick a camera by name instead of a fragile index.

OpenCV numbers macOS cameras by sorting their unique IDs, so an iPhone used
as a Continuity Camera can land on index 0 and be opened instead of the
built-in webcam. By default we prefer a built-in camera and skip phones.
"""
import time
from typing import List, Optional, Tuple

import cv2

Camera = Tuple[int, str]  # (OpenCV index, device name)

PHONE_HINTS = ("iphone", "ipad", "desk view", "continuity")
BUILTIN_HINTS = ("facetime", "built-in", "integrated", "internal")


def list_cameras() -> List[Camera]:
    """Cameras as (index, name), using the same indices as cv2.VideoCapture."""
    try:
        devices = cv2.videoio_registry.enumerateDevices(cv2.CAP_ANY)
    except AttributeError:  # OpenCV < 5.1 cannot enumerate devices
        return []
    seen, cams = set(), []
    for d in devices:
        if d.cam_idx not in seen:
            seen.add(d.cam_idx)
            cams.append((d.cam_idx, d.cam_name or f"Camera {d.cam_idx}"))
    return cams


def warm_up(cap, min_s=1.0, max_s=5.0, min_brightness=35):
    """Discard frames while the camera's auto-exposure settles.

    The first frames from a webcam are often nearly black, and dark eyes
    look 'closed' to the classifier, which used to cause a false alarm
    right after start-up."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_s:
        ok, frame = cap.read()
        if ok and time.monotonic() - t0 >= min_s and frame.mean() >= min_brightness:
            return frame
    return None


def choose_camera(cameras: List[Camera], query: Optional[str] = None) -> Camera:
    """Return the camera matching `query` (case-insensitive substring), or
    the best default: a built-in camera, else the first non-phone camera."""
    if query:
        matches = [c for c in cameras if query.lower() in c[1].lower()]
        if not matches:
            available = ", ".join(f"{i}: {n}" for i, n in cameras) or "none found"
            raise SystemExit(f"No camera matching {query!r}. Available: {available}")
        return matches[0]
    if not cameras:
        return (0, "default camera")
    lower = [(i, n, n.lower()) for i, n in cameras]
    for i, n, low in lower:
        if any(h in low for h in BUILTIN_HINTS):
            return (i, n)
    for i, n, low in lower:
        if not any(h in low for h in PHONE_HINTS):
            return (i, n)
    return cameras[0]  # only phones available: use one rather than fail

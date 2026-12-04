"""Per-driver calibration (stored outside the repo).

The CNN was trained on infrared images. On a particular person's RGB
webcam, the best open/closed cut-off can sit away from 0.5, and one eye can
be unreliable (side lighting, glare on glasses, hair). `python -m
drowsiness.calibrate` records both eyes open and closed, then picks the eye
combination and threshold that separate them best. The app loads them.
"""
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

CALIBRATION_FILE = Path(os.environ.get("DROWSINESS_CALIBRATION",
                                       Path.home() / ".config" / "driver-drowsiness" / "calibration.json"))


def fit_threshold(p_open, p_closed) -> dict:
    """Threshold that maximises balanced accuracy (middle of the best range)."""
    p_open, p_closed = np.asarray(p_open, float), np.asarray(p_closed, float)
    candidates = np.linspace(0.01, 0.99, 99)
    bal = np.array([((p_open < t).mean() + (p_closed >= t).mean()) / 2 for t in candidates])
    t = float(np.median(candidates[bal >= bal.max() - 1e-9]))
    return {
        "threshold": round(t, 3),
        "open_accuracy": float((p_open < t).mean()),
        "closed_accuracy": float((p_closed >= t).mean()),
        "balanced_accuracy": float(((p_open < t).mean() + (p_closed >= t).mean()) / 2),
        "accuracy_at_default_0.5": float(((p_open < 0.5).mean() + (p_closed >= 0.5).mean()) / 2),
    }


def fit_calibration(eyes_open: np.ndarray, eyes_closed: np.ndarray) -> dict:
    """eyes_open / eyes_closed: (frames, 2) per-eye P(closed) arrays.

    Tries both eyes averaged and each eye alone; keeps the best. Averaging is
    preferred unless a single eye is clearly better (> 2 points), because two
    eyes are more robust to momentary occlusion."""
    eyes_open, eyes_closed = np.asarray(eyes_open, float), np.asarray(eyes_closed, float)
    options = {
        "mean": (eyes_open.mean(1), eyes_closed.mean(1)),
        "eye1": (eyes_open[:, 0], eyes_closed[:, 0]),
        "eye2": (eyes_open[:, 1], eyes_closed[:, 1]),
    }
    fits = {mode: fit_threshold(*pc) for mode, pc in options.items()}
    best_single = max(("eye1", "eye2"), key=lambda m: fits[m]["balanced_accuracy"])
    mode = best_single if fits[best_single]["balanced_accuracy"] > fits["mean"]["balanced_accuracy"] + 0.02 else "mean"
    return {"mode": mode, **fits[mode], "open_frames": int(len(eyes_open)),
            "closed_frames": int(len(eyes_closed)),
            "per_option_balanced_accuracy": {m: round(f["balanced_accuracy"], 3) for m, f in fits.items()}}


def save_calibration(result: dict, path: Path = CALIBRATION_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    return path


def load_calibration(path: Path = CALIBRATION_FILE) -> Optional[dict]:
    """{'threshold': float, 'mode': 'mean'|'eye1'|'eye2'} or None."""
    try:
        data = json.loads(Path(path).read_text())
        return {"threshold": float(data["threshold"]), "mode": data.get("mode", "mean")}
    except (OSError, ValueError, KeyError, TypeError):
        return None

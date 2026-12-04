"""Face detection, eye cropping and eye-state classification (OpenCV only)."""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .preprocess import EYE_SIZE, preprocess_eye

MODELS = Path(__file__).resolve().parent.parent / "models"
Box = Tuple[int, int, int, int]  # x, y, w, h


@dataclass
class Eye:
    box: Box
    crop: np.ndarray
    p_closed: float = float("nan")


@dataclass
class FaceResult:
    box: Box
    score: float
    eyes: List[Eye]


class FaceEyeDetector:
    """YuNet face detector; eyes are cropped around its eye landmarks.

    The crop is a square of side `eye_scale` x inter-ocular distance,
    roughly the framing of the MRL training images.
    """

    def __init__(self, model_path=MODELS / "face_detection_yunet_2023mar.onnx",
                 score_threshold=0.7, eye_scale=0.6):
        self.det = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold, 0.3, 50)
        self.eye_scale = eye_scale

    def detect(self, frame: np.ndarray) -> Optional[FaceResult]:
        h, w = frame.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(frame)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3])  # largest face = the driver
        box = tuple(int(v) for v in f[:4])
        eye_pts = [(f[4], f[5]), (f[6], f[7])]     # right eye, left eye (image coords)
        iod = float(np.hypot(f[4] - f[6], f[5] - f[7]))
        side = max(8, int(iod * self.eye_scale))
        eyes = []
        for cx, cy in eye_pts:
            x0, y0 = int(cx - side / 2), int(cy - side / 2)
            x0c, y0c = max(0, x0), max(0, y0)
            x1c, y1c = min(w, x0 + side), min(h, y0 + side)
            if x1c - x0c < 4 or y1c - y0c < 4:
                continue
            eyes.append(Eye((x0c, y0c, x1c - x0c, y1c - y0c), frame[y0c:y1c, x0c:x1c]))
        return FaceResult(box, float(f[-1]), eyes)


EYE_MODES = ("mean", "eye1", "eye2")  # eye1/eye2 = left/right eye in the image


def closed_probability(face: Optional[FaceResult], classifier: "EyeStateClassifier",
                       mode: str = "mean") -> Optional[float]:
    """Score the face's eyes and combine them into one P(closed), or None.

    mode "mean" averages both eyes. "eye1"/"eye2" use a single eye, chosen by
    calibration when the other one is unreliable for this driver (e.g. glare
    or side lighting makes one eye always look closed). Requiring *both*
    eyes to look closed was tried and rejected: it missed real sleep."""
    if face is None or not face.eyes:
        return None
    probs = classifier.predict([e.crop for e in face.eyes])
    for e, p in zip(face.eyes, probs):
        e.p_closed = float(p)
    if mode in ("eye1", "eye2") and len(probs) == 2:
        return float(probs[0 if mode == "eye1" else 1])
    return float(probs.mean())


class EyeStateClassifier:
    """Runs the exported ONNX CNN with OpenCV DNN. Outputs P(eye closed)."""

    def __init__(self, model_path=MODELS / "eye_state.onnx"):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} not found - run training/train.py first")
        self.net = cv2.dnn.readNetFromONNX(str(model_path))

    def predict(self, crops: List[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.empty(0, dtype=np.float32)
        batch = np.stack([preprocess_eye(c) for c in crops])[:, None]  # N,1,H,W
        assert batch.shape[-1] == EYE_SIZE
        self.net.setInput(batch)
        logits = self.net.forward().reshape(-1)
        return 1.0 / (1.0 + np.exp(-logits))

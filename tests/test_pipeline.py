"""Integration tests: face detection -> eye crops -> CNN -> monitor -> alarm.

Fixtures are public-domain NASA portraits (Wikimedia Commons). Their eyes are
open; "closed" frames are made by painting a synthetic eyelid over the eye
regions. That checks the pipeline is wired correctly end to end. It is not a
substitute for testing on real closed eyes (use the live webcam for that).
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from drowsiness.__main__ import main
from drowsiness.vision import EyeStateClassifier, FaceEyeDetector

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("*.jpg"))


@pytest.fixture(scope="module")
def detector():
    return FaceEyeDetector()


@pytest.fixture(scope="module")
def classifier():
    return EyeStateClassifier()


def close_eyes(img, face):
    out = img.copy()
    for e in face.eyes:
        x, y, w, h = e.box
        ix, iy, iw, ih = x + w // 6, y + h // 4, w * 2 // 3, h // 2
        skin = img[min(img.shape[0] - 1, y + h):min(img.shape[0], y + h + ih), ix:ix + iw]
        patch = cv2.GaussianBlur(cv2.resize(skin, (iw, ih)), (5, 5), 0)
        out[iy:iy + ih, ix:ix + iw] = patch
        cv2.ellipse(out, (ix + iw // 2, iy + ih // 2), (iw // 2, max(1, ih // 5)), 0, 10, 170,
                    (40, 30, 30), max(1, h // 12), cv2.LINE_AA)
    return out


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_detects_face_and_both_eyes(detector, path):
    face = detector.detect(cv2.imread(str(path)))
    assert face is not None and face.score > 0.8
    assert len(face.eyes) == 2
    (rx, _, _, _), (lx, _, _, _) = face.eyes[0].box, face.eyes[1].box
    fx, _, fw, _ = face.box
    assert fx <= rx < lx <= fx + fw  # eyes inside the face, in order


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_open_eyes_classified_open(detector, classifier, path):
    face = detector.detect(cv2.imread(str(path)))
    assert (classifier.predict([e.crop for e in face.eyes]) < 0.5).all()


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_synthetic_closed_eyes_classified_closed(detector, classifier, path):
    img = cv2.imread(str(path))
    shut = close_eyes(img, detector.detect(img))
    face = detector.detect(shut)
    assert face is not None
    assert (classifier.predict([e.crop for e in face.eyes]) >= 0.5).all()


def test_no_face_returns_none(detector):
    assert detector.detect(np.full((480, 640, 3), 127, np.uint8)) is None


def test_end_to_end_video_raises_alarm_once(tmp_path, detector):
    """4 s open (with a blink) -> 3 s closed -> 3 s open, at 15 fps."""
    img = cv2.imread(str(FIXTURES[0]))
    shut = close_eyes(img, detector.detect(img))
    fps = 15
    timeline = [(img, 2.0), (shut, 0.27), (img, 1.73), (shut, 3.0), (img, 3.0)]
    video = tmp_path / "clip.mp4"
    h, w = img.shape[:2]
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for frame, secs in timeline:
        for _ in range(round(secs * fps)):
            vw.write(frame)
    vw.release()

    out = tmp_path / "annotated.mp4"
    summary = main(["--source", str(video), "--no-display", "--no-sound", "--output", str(out),
                    "--threshold", "0.5"])  # ignore any calibration saved on this machine
    assert summary["frames"] == 150
    assert len(summary["alarm_starts_s"]) == 1           # the blink must not alarm
    assert 5.4 <= summary["alarm_starts_s"][0] <= 5.7    # 4 s + 1.5 s closure threshold
    assert summary["state_frames"]["Sleeping"] > 0
    assert out.exists() and out.stat().st_size > 10_000

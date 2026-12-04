"""Drive `python -m drowsiness.calibrate` end to end with a fake camera."""
import json
import time
from pathlib import Path

import cv2

from drowsiness import calibrate, calibration
from test_pipeline import close_eyes

PORTRAIT = Path(__file__).parent / "fixtures" / "ride.jpg"


class FakeCamera:
    """Eyes open for the first phase, closed after the beep (wall-clock based)."""
    switch_at = None

    def __init__(self, *_):
        from drowsiness.vision import FaceEyeDetector
        self.open = cv2.imread(str(PORTRAIT))
        self.closed = close_eyes(self.open, FaceEyeDetector().detect(self.open))

    def isOpened(self):
        return True

    def read(self):
        time.sleep(1 / 30)
        late = FakeCamera.switch_at is not None and time.monotonic() >= FakeCamera.switch_at
        return True, (self.closed if late else self.open).copy()

    def release(self):
        pass


class SilentAlarm:
    def trigger(self):
        if FakeCamera.switch_at is None:      # first beep = "close your eyes"
            FakeCamera.switch_at = time.monotonic()

    def stop(self):
        pass


def test_calibrate_saves_working_threshold(tmp_path, monkeypatch):
    out = tmp_path / "calibration.json"
    monkeypatch.setattr(calibration, "CALIBRATION_FILE", out)
    monkeypatch.setattr(calibrate, "CALIBRATION_FILE", out)
    monkeypatch.setattr(calibrate, "save_calibration", lambda r: calibration.save_calibration(r, out))
    monkeypatch.setattr(calibrate.cv2, "VideoCapture", FakeCamera)
    monkeypatch.setattr(calibrate, "Alarm", SilentAlarm)
    monkeypatch.setattr(calibrate, "warm_up", lambda cap: None)
    FakeCamera.switch_at = None

    res = calibrate.main(["--source", "0", "--seconds", "2", "--no-display"])

    assert res["balanced_accuracy"] == 1.0
    saved = json.loads(out.read_text())
    assert saved["mode"] in ("mean", "eye1", "eye2") and 0 < saved["threshold"] < 1
    assert calibration.load_calibration(out)["threshold"] == saved["threshold"]
    assert (tmp_path / "calibration_eyes.png").exists()

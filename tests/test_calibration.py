import numpy as np
import pytest

from drowsiness.calibration import fit_calibration, fit_threshold, load_calibration, save_calibration
from drowsiness.vision import Eye, FaceResult, closed_probability


def test_threshold_between_well_separated_groups():
    rng = np.random.default_rng(0)
    res = fit_threshold(rng.uniform(0.0, 0.2, 100), rng.uniform(0.8, 1.0, 100))
    assert 0.2 < res["threshold"] < 0.8
    assert res["open_accuracy"] == res["closed_accuracy"] == 1.0


def test_threshold_moves_when_model_is_biased_for_this_person():
    # On this person's webcam even open eyes score ~0.55-0.7, closed ~0.9-1.0:
    # the default 0.5 would call everything closed; calibration fixes it.
    rng = np.random.default_rng(1)
    p_open, p_closed = rng.uniform(0.55, 0.70, 200), rng.uniform(0.90, 1.0, 200)
    res = fit_threshold(p_open, p_closed)
    assert res["accuracy_at_default_0.5"] == 0.5
    assert 0.70 < res["threshold"] < 0.90
    assert res["open_accuracy"] == res["closed_accuracy"] == 1.0


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "cal.json"
    save_calibration({"threshold": 0.73, "mode": "eye1"}, path)
    assert load_calibration(path) == {"threshold": 0.73, "mode": "eye1"}
    assert load_calibration(tmp_path / "missing.json") is None
    (tmp_path / "old.json").write_text('{"threshold": 0.6}')      # files from before per-eye mode
    assert load_calibration(tmp_path / "old.json") == {"threshold": 0.6, "mode": "mean"}


class FakeClassifier:
    def __init__(self, probs):
        self.probs = np.array(probs)

    def predict(self, crops):
        return self.probs[:len(crops)]


def face_with_eyes(n):
    return FaceResult((0, 0, 10, 10), 0.9, [Eye((0, 0, 4, 4), np.zeros((4, 4, 3), np.uint8)) for _ in range(n)])


def test_frame_uses_mean_of_both_eyes():
    assert closed_probability(face_with_eyes(2), FakeClassifier([0.98, 0.02])) == pytest.approx(0.50)
    assert closed_probability(face_with_eyes(2), FakeClassifier([0.97, 0.91])) == pytest.approx(0.94)


def test_single_detected_eye_is_used_and_no_face_is_none():
    assert closed_probability(face_with_eyes(1), FakeClassifier([0.8])) == 0.8
    assert closed_probability(None, FakeClassifier([])) is None


def test_unreliable_eye_is_dropped():
    # Pattern from a real live log: the right eye (in the image) reads "closed"
    # whether or not it is - it carries no information - and averaging lets it
    # swamp the good eye. Using the left eye alone separates cleanly.
    rng = np.random.default_rng(2)
    n = 150
    eyes_open = np.c_[rng.uniform(0.0, 0.5, n), rng.uniform(0.6, 1.0, n)]
    eyes_closed = np.c_[rng.uniform(0.6, 1.0, n), rng.uniform(0.6, 1.0, n)]
    res = fit_calibration(eyes_open, eyes_closed)
    assert res["mode"] == "eye1"
    assert res["balanced_accuracy"] == 1.0
    assert res["per_option_balanced_accuracy"]["mean"] < 0.97


def test_biased_eye_kept_when_averaging_still_separates():
    # One eye reads high (~0.9) when open but higher still when closed:
    # averaging with a raised threshold works, so both eyes are kept.
    rng = np.random.default_rng(4)
    n = 150
    eyes_open = np.c_[rng.uniform(0.0, 0.4, n), rng.uniform(0.85, 1.0, n)]
    eyes_closed = np.c_[rng.uniform(0.75, 1.0, n), rng.uniform(0.9, 1.0, n)]
    res = fit_calibration(eyes_open, eyes_closed)
    assert res["mode"] == "mean" and res["balanced_accuracy"] == 1.0
    assert res["threshold"] > 0.7      # default 0.5 would have raised false alarms


def test_both_eyes_kept_when_both_reliable():
    rng = np.random.default_rng(3)
    eyes_open = rng.uniform(0.0, 0.3, (150, 2))
    eyes_closed = rng.uniform(0.7, 1.0, (150, 2))
    assert fit_calibration(eyes_open, eyes_closed)["mode"] == "mean"


def test_single_eye_modes():
    face = face_with_eyes(2)
    assert closed_probability(face, FakeClassifier([0.2, 0.9]), "eye1") == pytest.approx(0.2)
    assert closed_probability(face, FakeClassifier([0.2, 0.9]), "eye2") == pytest.approx(0.9)
    # only one eye found: fall back to it rather than fail
    assert closed_probability(face_with_eyes(1), FakeClassifier([0.7]), "eye2") == pytest.approx(0.7)

"""Measure the eye-state model on *your* face and save a personal threshold.

    python -m drowsiness.calibrate            # built-in webcam
    python -m drowsiness.calibrate --camera iphone

Two 6-second phases: look ahead normally with eyes open, then, at the
beep, keep your eyes closed until the double beep. The report shows how
well the model separates the two on your webcam and lighting. The chosen
threshold goes to ~/.config/driver-drowsiness/calibration.json, and the app
picks it up automatically. Eye crops are saved next to it so you can check
what the model saw. Nothing leaves your machine.
"""
import argparse
import time

import cv2
import numpy as np

from .alerts import Alarm
from .calibration import CALIBRATION_FILE, fit_calibration, save_calibration
from .cameras import choose_camera, list_cameras, warm_up
from .vision import EyeStateClassifier, FaceEyeDetector, closed_probability

PHASES = [("open", "Look ahead normally - eyes OPEN"), ("closed", "Close your eyes until the double beep")]


def record_phase(cap, detector, classifier, seconds, settle, banner, show):
    """Returns (frames x 2) per-eye P(closed), sample eye crops, frames missed."""
    pairs, crops, misses, t0 = [], [], 0, time.monotonic()
    while (el := time.monotonic() - t0) < seconds:
        ok, frame = cap.read()
        if not ok:
            continue
        face = detector.detect(frame)
        closed_probability(face, classifier)  # fills e.p_closed for each eye
        if el >= settle:  # ignore the moment of opening/closing the eyes
            if face is None or len(face.eyes) != 2:
                misses += 1
            else:
                pairs.append([face.eyes[0].p_closed, face.eyes[1].p_closed])
                if len(crops) < 8 and len(pairs) % 5 == 0:
                    crops.append(np.hstack([cv2.resize(e.crop, (96, 96)) for e in face.eyes]))
        if show:
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (20, 20, 20), -1)
            cv2.putText(frame, f"{banner}  ({seconds - el:.0f}s)", (15, 45), cv2.FONT_HERSHEY_SIMPLEX,
                        1.1, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Calibration", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                raise SystemExit("Calibration cancelled")
    return np.array(pairs).reshape(-1, 2), crops, misses


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", help="camera name (part of it), e.g. 'facetime'")
    ap.add_argument("--source", type=int, help="camera index instead of name")
    ap.add_argument("--seconds", type=float, default=6.0, help="length of each phase")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args(argv)

    if args.source is not None:
        index, name = args.source, dict(list_cameras()).get(args.source, f"camera {args.source}")
    else:
        index, name = choose_camera(list_cameras(), args.camera)
    print(f"Camera {index}: {name}")
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {name!r} - check camera permissions for your terminal")
    warm_up(cap)
    detector, classifier, beep = FaceEyeDetector(), EyeStateClassifier(), Alarm()

    results = {}
    for i, (key, banner) in enumerate(PHASES):
        print(f"\n>>> {banner} ({args.seconds:.0f}s)")
        if key == "closed":
            beep.trigger()
        results[key] = record_phase(cap, detector, classifier, args.seconds, 1.0, banner, not args.no_display)
    beep.trigger(); time.sleep(0.7); beep.trigger()
    cap.release()
    cv2.destroyAllWindows()

    (e_open, crops_o, miss_o), (e_closed, crops_c, miss_c) = results["open"], results["closed"]
    if len(e_open) < 10 or len(e_closed) < 10:
        raise SystemExit(f"Too few frames with both eyes detected (open {len(e_open)}, closed {len(e_closed)}). "
                         "Sit facing the camera in good light and try again.")
    res = fit_calibration(e_open, e_closed)
    res.update(camera=name, no_face_frames=miss_o + miss_c, created=time.strftime("%Y-%m-%d %H:%M:%S"),
               median_per_eye_when_open=np.median(e_open, 0).round(3).tolist(),
               median_per_eye_when_closed=np.median(e_closed, 0).round(3).tolist())

    balanced = res["balanced_accuracy"]
    names = {"mean": "both eyes averaged", "eye1": "left eye in image only", "eye2": "right eye in image only"}
    print("\n=== Calibration report ===")
    print(f"frames: {res['open_frames']} open, {res['closed_frames']} closed "
          f"({res['no_face_frames']} without both eyes detected)")
    for i, side in enumerate(("left", "right")):
        print(f"{side:5s} eye in image: median P(closed) {res['median_per_eye_when_open'][i]:.2f} when open, "
              f"{res['median_per_eye_when_closed'][i]:.2f} when closed")
    acc = res["per_option_balanced_accuracy"]
    print(f"separation: both {acc['mean']:.0%} | left only {acc['eye1']:.0%} | right only {acc['eye2']:.0%}")
    print(f"chosen: {names[res['mode']]}, threshold {res['threshold']:.2f} -> "
          f"open {res['open_accuracy']:.1%}, closed {res['closed_accuracy']:.1%}")
    if res["mode"] != "mean":
        bad = "right" if res["mode"] == "eye1" else "left"
        print(f"note: the {bad} eye (in the image) is unreliable here - usually side lighting, glare "
              "on glasses or hair. Even, front lighting would let both eyes be used.")

    crop_file = CALIBRATION_FILE.with_name("calibration_eyes.png")
    tiles = crops_o[:4] + crops_c[:4]
    if tiles:
        crop_file.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(crop_file), np.vstack(tiles))
        print(f"eye crops the model saw (top 4 rows open, bottom 4 closed): {crop_file}")

    if balanced < 0.75:
        print("\nThe model could not reliably tell your open and closed eyes apart in these conditions, "
              "so the calibration was NOT saved. Try brighter, even front lighting, avoid glare on "
              "glasses, and keep the camera at eye level.")
        return res
    path = save_calibration(res)
    print(f"\nSaved to {path}. The app will now use {names[res['mode']]}, threshold {res['threshold']:.2f}.")
    return res


if __name__ == "__main__":
    main()

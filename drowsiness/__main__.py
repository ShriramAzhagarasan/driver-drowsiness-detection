"""Real-time driver drowsiness detection.

    python -m drowsiness                      # built-in webcam (skips iPhone Continuity Camera)
    python -m drowsiness --list-cameras       # show available cameras
    python -m drowsiness --camera iphone      # pick a camera by (part of) its name
    python -m drowsiness --source 1           # or by OpenCV index
    python -m drowsiness --source clip.mp4 --output annotated.mp4 --no-display
    python -m drowsiness --email              # also e-mail alerts (see alerts.py)

Press Esc or q to quit.
"""
import argparse
import json
import logging
import time

import cv2

from .alerts import Alarm, EmailAlert
from .calibration import CALIBRATION_FILE, load_calibration
from .cameras import choose_camera, list_cameras, warm_up
from .monitor import DrowsinessMonitor, State
from .vision import EyeStateClassifier, FaceEyeDetector, closed_probability

RED, GREEN, AMBER, WHITE, GREY = (40, 40, 230), (80, 200, 80), (0, 170, 255), (255, 255, 255), (160, 160, 160)
STATE_COLOR = {State.AWAKE: GREEN, State.DROWSY: AMBER, State.SLEEPING: RED,
               State.NO_FACE: GREY, State.WARMING_UP: WHITE}


def draw(frame, face, reading, fps, border, threshold=0.5):
    h, w = frame.shape[:2]
    if face is not None:
        x, y, fw, fh = face.box
        cv2.rectangle(frame, (x, y), (x + fw, y + fh), (255, 160, 60), 2)
        for e in face.eyes:
            ex, ey, ew, eh = e.box
            cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), RED if e.p_closed >= threshold else GREEN, 2)
        if face.eyes:
            any_closed = all(e.p_closed >= threshold for e in face.eyes)
            label = "P(closed) " + " / ".join(f"{e.p_closed:.2f}" for e in face.eyes)
            cv2.putText(frame, label, (x, max(78, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        RED if any_closed else GREEN, 1, cv2.LINE_AA)

    # status panel
    cv2.rectangle(frame, (0, 0), (w, 64), (20, 20, 20), -1)
    color = STATE_COLOR[reading.state]
    cv2.putText(frame, f"Status: {reading.state.value}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Eyes closed {reading.closed_for:4.1f}s   FPS {fps:4.1f}", (12, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    # PERCLOS bar
    bx, bw = w - 230, 200
    cv2.putText(frame, f"PERCLOS {reading.perclos * 100:4.1f}%", (bx, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (bx, 32), (bx + bw, 48), GREY, 1)
    cv2.rectangle(frame, (bx, 32), (bx + int(bw * min(reading.perclos, 1)), 48), color, -1)
    if reading.alarm:  # pulsing red border, as in the original prototype
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), RED, border)
        cv2.putText(frame, "WAKE UP!", (w // 2 - 110, h - 30), cv2.FONT_HERSHEY_DUPLEX, 1.6, RED, 3, cv2.LINE_AA)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="camera index or video file path (default: built-in webcam)")
    ap.add_argument("--camera", help="choose a camera by (part of) its name, e.g. 'facetime' or 'iphone'")
    ap.add_argument("--list-cameras", action="store_true", help="list available cameras and exit")
    ap.add_argument("--output", help="write the annotated video to this .mp4 path")
    ap.add_argument("--no-display", action="store_true", help="don't open a window (headless)")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--email", action="store_true", help="send e-mail alerts (configure SMTP_* env vars)")
    ap.add_argument("--window", type=float, default=10.0, help="PERCLOS window in seconds")
    ap.add_argument("--alarm-after", type=float, default=1.5, help="alarm after eyes closed this many seconds")
    ap.add_argument("--summary", help="write a JSON summary of states/alarms to this path")
    ap.add_argument("--log", help="write per-frame numbers (eye probabilities, state) to this CSV")
    ap.add_argument("--threshold", type=float,
                    help="P(closed) cut-off; overrides the saved calibration (default 0.5)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.list_cameras:
        cams = list_cameras()
        default = choose_camera(cams)[0] if cams else None
        for i, name in cams:
            print(f"{i}: {name}{'   <- default' if i == default else ''}")
        if not cams:
            print("No cameras could be listed (requires OpenCV >= 5.1); try --source 0, 1, ...")
        return None

    if args.source is not None and not args.source.isdigit():
        live, source, label = False, args.source, args.source       # video file
    else:
        live = True
        if args.source is not None:
            source = int(args.source)
            label = dict(list_cameras()).get(source, f"camera {source}")
        else:
            source, label = choose_camera(list_cameras(), args.camera)
        logging.info("Using camera %d: %s  (see --list-cameras / --camera)", source, label)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {label!r}"
                         + (" - on macOS, allow camera access for your terminal in System Settings > Privacy" if live else ""))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    detector, classifier = FaceEyeDetector(), EyeStateClassifier()
    cal = None if args.threshold is not None else load_calibration()
    if args.threshold is not None:
        threshold, eye_mode, origin = args.threshold, "mean", "--threshold"
    elif cal:
        threshold, eye_mode, origin = cal["threshold"], cal["mode"], f"calibration ({CALIBRATION_FILE})"
    else:
        threshold, eye_mode, origin = 0.5, "mean", "default - run `python -m drowsiness.calibrate` to personalise"
    logging.info("Eye-closed threshold %.2f using %s, from %s", threshold, eye_mode, origin)
    monitor = DrowsinessMonitor(window_s=args.window, alarm_after_s=args.alarm_after,
                                closed_threshold=threshold)
    alarm = Alarm(enabled=not args.no_sound)
    mailer = EmailAlert() if args.email else None

    if live:
        warm_up(cap)  # skip dark auto-exposure frames before monitoring starts
    writer, frame_idx, t_start, fps, border = None, 0, time.monotonic(), 0.0, 2
    state_frames, alarms, alarm_ends, in_alarm = {s.value: 0 for s in State}, [], [], False
    log = None
    if args.log:
        log = open(args.log, "w", newline="")
        log.write("t,face,p_eye1,p_eye2,p_closed,state,closed_for,perclos,alarm\n")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        tick = time.monotonic()
        # live: wall-clock time; file: video time, so results are reproducible
        t = tick - t_start if live else frame_idx / src_fps

        face = detector.detect(frame)
        p_closed = closed_probability(face, classifier, eye_mode)
        reading = monitor.update(t, p_closed)
        state_frames[reading.state.value] += 1
        if log:
            eyes = [f"{e.p_closed:.3f}" for e in face.eyes] if face else []
            eyes += [""] * (2 - len(eyes))
            log.write(f"{t:.3f},{int(face is not None)},{eyes[0]},{eyes[1]},"
                      f"{'' if p_closed is None else f'{p_closed:.3f}'},{reading.state.value},"
                      f"{reading.closed_for:.2f},{reading.perclos:.3f},{int(reading.alarm)}\n")

        if reading.alarm:
            alarm.trigger()
            border = border + 2 if border < 16 else 2
            if not in_alarm:
                alarms.append(round(t, 2))
                logging.info("ALARM at %.1fs (eyes closed %.1fs, PERCLOS %.0f%%%s)", t, reading.closed_for,
                             reading.perclos * 100, ", face lost - head down?" if face is None else "")
                if mailer:
                    mailer.trigger(f"Eyes closed for {reading.closed_for:.1f}s, PERCLOS {reading.perclos:.0%}.")
        elif in_alarm:
            alarm.stop()  # eyes open again: silence immediately
            alarm_ends.append(round(t, 2))
            logging.info("Alarm cleared at %.1fs", t)
        in_alarm = reading.alarm

        dt = time.monotonic() - tick
        fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-3)) if frame_idx else 1.0 / max(dt, 1e-3)
        draw(frame, face, reading, fps, border, threshold)

        if args.output:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (w, h))
            writer.write(frame)
        if not args.no_display:
            cv2.imshow("Driver Drowsiness Detection", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        frame_idx += 1

    cap.release()
    alarm.stop()
    if writer:
        writer.release()
    if log:
        log.close()
        logging.info("Per-frame log written to %s", args.log)
    cv2.destroyAllWindows()
    summary = {"frames": frame_idx, "state_frames": state_frames,
               "alarm_starts_s": alarms, "alarm_ends_s": alarm_ends}
    logging.info("Summary: %s", json.dumps(summary))
    if args.summary:
        with open(args.summary, "w") as f:
            json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    main()

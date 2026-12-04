# Driver Drowsiness Detection

Real-time webcam system that watches a driver's eyes and sounds an alarm when they start falling asleep.
A small CNN classifies each eye as open or closed. A time-based **PERCLOS** monitor (percentage of eye
closure, a standard fatigue measure) turns those per-frame predictions into an *Awake / Drowsy / Sleeping*
state, with an immediate alarm for any closure longer than 1.5 s.

- **95.0% ± 2.6% accuracy, ROC-AUC 0.993** on people the model has never seen (5-fold cross-validation grouped by person, all 84,898 MRL Eye images)
- **~145 FPS on a laptop CPU**. Inference needs only OpenCV + NumPy, with no TensorFlow or PyTorch at runtime
- Blink-proof, frame-rate-independent alerting, covered by 49 automated tests

<!-- Add a demo GIF here: python -m drowsiness --output demo.mp4, then convert to docs/demo.gif -->

## How it works

```
 webcam frame
     │
     ▼
 YuNet face detector ──► 5 facial landmarks
     │                        │
     │        eye crops sized from inter-ocular distance
     ▼                        ▼
 32×32 grayscale, histogram-equalised  ──►  EyeNet CNN (139k params, ONNX via OpenCV DNN)
                                                 │
                                       P(closed) per eye, averaged
                                                 ▼
                         DrowsinessMonitor (time-based, FPS-independent)
                         ├─ PERCLOS over a 10 s window
                         │     < 15% Awake · 15–35% Drowsy · ≥ 35% Sleeping
                         └─ closure episode ≥ 1.5 s ──► Sleeping immediately
                              (tolerates misread frames; a head drop mid-closure keeps counting)
                                                 ▼
                    alarm sound · pulsing red border · optional e-mail alert
```

| Module | Responsibility |
|---|---|
| [`drowsiness/vision.py`](drowsiness/vision.py) | Face detection (YuNet), landmark-based eye cropping, ONNX eye-state classifier |
| [`drowsiness/preprocess.py`](drowsiness/preprocess.py) | Single preprocessing function shared by training and inference (no train/serve skew) |
| [`drowsiness/monitor.py`](drowsiness/monitor.py) | PERCLOS + continuous-closure state machine |
| [`drowsiness/alerts.py`](drowsiness/alerts.py) | Non-blocking alarm; rate-limited SMTP alert configured via environment variables |
| [`drowsiness/__main__.py`](drowsiness/__main__.py) | CLI: webcam or video file, on-screen overlay, annotated video export, JSON summary |
| [`training/train.py`](training/train.py) | Dataset loading, augmentation, training, subject-grouped CV, metrics/plots, ONNX export |

## Results

Trained on the [MRL Eye Dataset](http://mrl.cs.vsb.cz/eyedataset): 84,898 infrared eye crops from 37 people,
labelled open/closed, with annotations for glasses, reflections and lighting.

**Every split is by person.** Images of the same person are highly similar, so a random image-level
split lets the model memorise faces and inflates accuracy. Here no test subject is ever seen in training.

| Evaluation | Accuracy | Recall (closed) | Precision (closed) | ROC-AUC |
|---|---|---|---|---|
| 5-fold CV grouped by subject, all 37 people ([`cv_metrics.json`](docs/cv_metrics.json)) | **95.0% ± 2.6** | 94.1% ± 6.4 | 94.6% ± 5.5 | **0.993 ± 0.002** |
| Shipped model, 8 held-out people ([`metrics.json`](docs/metrics.json)) | 93.7% | 95.7% | 94.2% | 0.977 |

![Training curves, ROC and confusion matrix](docs/training_results.png)

Accuracy by capture condition (held-out people):

| Condition | Accuracy | | Condition | Accuracy |
|---|---|---|---|---|
| No glasses | 96.4% | | No reflections | 95.2% |
| Glasses | 90.4% | | Low reflections | 95.0% |
| Good lighting | 97.5% | | **High reflections** | **75.3%** |
| Bad lighting | 93.3% | | | |

**Error analysis.** Most of the remaining errors are glasses with strong infrared glare, where a specular
highlight sits where the pupil would be. Some of these labels look ambiguous even to a human:

![Hardest test examples](docs/hardest_examples.png)

AUC stays above 0.99 in every fold, but recall at the default 0.5 threshold varies (81–99%). The model
ranks open and closed eyes well, but the best cut-off differs between people, so the threshold is
configurable (`DrowsinessMonitor(closed_threshold=...)`). Per-driver calibration would be a natural next step.

## Quick start

```bash
git clone https://github.com/ShriramAzhagarasan/driver-drowsiness-detection.git && cd driver-drowsiness-detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # just opencv-python + numpy
python -m drowsiness.calibrate           # once: ~12 s, measures the model on your face
python -m drowsiness                     # built-in webcam; Esc or q to quit
```

Or with [uv](https://docs.astral.sh/uv/): `uv run --with-requirements requirements.txt python -m drowsiness`

On macOS, allow camera access for your terminal or IDE in *System Settings → Privacy & Security → Camera*.

**Camera selection.** OpenCV numbers macOS cameras by sorting their unique IDs, so an iPhone used as a
Continuity Camera often becomes camera 0. The app therefore picks cameras by *name*, prefers the built-in
webcam and skips phones. Run `--list-cameras` to see them and `--camera iphone` to choose one explicitly.

**Calibration.** The model was trained on infrared images, so its best open/closed cut-off on a given
person's RGB webcam can differ from 0.5. `python -m drowsiness.calibrate` records about 6 s with eyes open
and 6 s with eyes closed (beep cues), then prints how well the two are separated on *your* face, for each
eye separately. With side lighting or glare on glasses, one eye can read "closed" all the time; calibration
detects this and uses the reliable eye alone. It saves the chosen eye mode and threshold to
`~/.config/driver-drowsiness/calibration.json`, which the app loads automatically,
along with the eye crops the model saw, for inspection. Nothing leaves your machine.

| Option | Default | |
|---|---|---|
| `--camera NAME` | built-in | Pick a camera by (part of) its name |
| `--list-cameras` | – | List cameras and exit |
| `--source` | – | Camera index or a video file path |
| `--threshold` | calibration, else `0.5` | P(closed) cut-off for one frame |
| `--output out.mp4` | – | Save the annotated video |
| `--no-display` / `--no-sound` | – | Headless / silent runs |
| `--window` | `10` | PERCLOS window (seconds) |
| `--alarm-after` | `1.5` | Alarm after eyes are closed this long (seconds) |
| `--summary out.json` | – | Write per-state frame counts and alarm timestamps |
| `--log frames.csv` | – | Per-frame eye probabilities and state, for debugging misses |
| `--email` | – | Also send an e-mail alert (below) |

**E-mail alerts** are rate-limited to one every 2 minutes and sent on a background thread, so a slow
SMTP server never stalls the video loop. Credentials come only from the environment:

```bash
export SMTP_HOST=smtp.gmail.com SMTP_PORT=587 SMTP_USER=you@gmail.com \
       SMTP_PASSWORD='<app password>' ALERT_TO=contact@example.com
python -m drowsiness --email
```

## Training and tests

```bash
pip install -r requirements-train.txt
# download http://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip and unzip to ~/.cache/driver-drowsiness/
python training/train.py            # ~3 min on an M-series Mac (MPS); writes models/eye_state.onnx + docs/
python training/train.py --cv 5     # subject-grouped cross-validation -> docs/cv_metrics.json
python -m pytest -q                 # 49 tests
```

The training run is seeded and reproduces the same metrics. After export, the script checks that OpenCV DNN
and PyTorch outputs agree (max difference ~1e-5).

The tests cover:
- **Monitor logic:** blinks never alarm, a 1.5 s closure does, PERCLOS drowsy/sleeping bands, recovery,
  face-loss handling, and identical behaviour at 10 and 60 FPS.
- **Vision:** face and both eyes are found on real portraits, and open eyes are classified as open.
- **End to end:** a synthetic 10 s video (open, blink, 3 s closed, open) runs through the real CLI. It must
  raise exactly one alarm, at 5.5 s ± 0.15.

The "closed" test frames paint a synthetic eyelid over real portraits. They prove the pipeline is wired
correctly but say nothing about real closed eyes. Check real-world behaviour live on a webcam.

## Limitations and next steps

- **Infrared to RGB domain gap.** MRL images are near-infrared. Histogram equalisation, heavy augmentation
  (framing jitter, gamma, blur, noise) and per-driver calibration narrow the gap, but fine-tuning on RGB
  webcam eyes would close it properly. The calibration crops are a natural starting dataset.
- **Looking down looks like sleeping.** A laptop camera above the screen sees lowered eyelids whenever
  the user looks at the keyboard. A dashboard camera at eye level avoids this; head-pose estimation would
  let the monitor ignore it.
- **Eyes only.** Yawning and head-nodding are also strong fatigue cues. YuNet's mouth landmarks could add a yawn detector.
- **Night driving** needs an IR camera. Conveniently, that is the domain the model was trained on.
- A short temporal model over eye-state sequences could replace the fixed PERCLOS bands.

## Background

This started as a team project for *Technical Answers for Real World Problems (CSE1901)* at VIT Vellore
(Pradeep Sudakar, Rithun Raagav M, Balamurugan R, Vishnu G, Shriram A; guide: Prof. Naga Raja G).
The original prototype used MTCNN + Haar cascades + a Keras CNN, with no training code, recorded accuracy or tests.
This repository is a ground-up rebuild by Shriram A:

| | Original prototype | This version |
|---|---|---|
| Face / eyes | MTCNN (TensorFlow) + Haar cascades over the whole frame, reloaded every frame | YuNet landmarks, eyes cropped inside the face |
| Eye model | Pretrained `.h5`, no training code or evaluation | Reproducible training, subject-grouped CV, per-condition analysis |
| Runtime deps | TensorFlow, Keras, MTCNN, pygame | OpenCV + NumPy |
| Drowsiness logic | Frame-count heuristic (depends on FPS) | Time-based PERCLOS + continuous-closure rule |
| E-mail | Sent only after the program exited; credentials hardcoded | Sent during the drowsy episode, rate-limited, credentials from env vars |
| Tests | None | 49 unit, integration and end-to-end tests |

## Credits

- Eye-state data: [MRL Eye Dataset](http://mrl.cs.vsb.cz/eyedataset), Media Research Lab, VŠB – Technical University of Ostrava
- Face detector: [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (MIT License), `models/face_detection_yunet_2023mar.onnx`
- Test portraits: public-domain NASA photographs via Wikimedia Commons (Neil Armstrong, Sally Ride, Mae Jemison)

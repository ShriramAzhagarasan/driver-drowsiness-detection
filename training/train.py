"""Train the eye-state CNN on the MRL Eye Dataset and export it to ONNX.

    python training/train.py --data ~/.cache/driver-drowsiness/mrlEyes_2018_01

Dataset: http://mrl.cs.vsb.cz/eyedataset  (84,898 infrared eye crops, 37 people)
Filename fields: subject_image_gender_glasses_eyestate_reflections_lighting_sensor

The split is by *person*: no subject in the test set is ever seen in
training, so the reported accuracy reflects generalisation to new drivers
rather than memorised faces.

Outputs: models/eye_state.onnx, docs/metrics.json, docs/*.png
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from drowsiness.preprocess import EYE_SIZE, preprocess_eye  # noqa: E402

RAW = 48  # images are cached at this size; augmentation crops down from it
FIELDS = ["subject", "image", "gender", "glasses", "eye_state", "reflections", "lighting", "sensor"]


# ----------------------------------------------------------------- data
def load_mrl(data_dir: Path, cache: Path):
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["images"], d["meta"].item()
    files = sorted(data_dir.glob("s*/*.png"))
    if not files:
        sys.exit(f"No MRL images found under {data_dir}")
    images = np.empty((len(files), RAW, RAW), np.uint8)
    meta = {k: [] for k in FIELDS}
    for i, f in enumerate(files):
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        images[i] = cv2.resize(img, (RAW, RAW), interpolation=cv2.INTER_AREA)
        for k, v in zip(FIELDS, f.stem.split("_")):
            meta[k].append(v)
    meta = {k: np.array(v) for k, v in meta.items()}
    np.savez(cache, images=images, meta=meta)
    return images, meta


def augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Simulate webcam crops: framing jitter, rotation, blur, lighting."""
    s = rng.uniform(0.7, 1.0)
    side = int(RAW * s)
    x0, y0 = rng.randint(0, RAW - side), rng.randint(0, RAW - side)
    img = img[y0:y0 + side, x0:x0 + side]
    if rng.random() < 0.5:
        img = img[:, ::-1]
    m = cv2.getRotationMatrix2D((side / 2, side / 2), rng.uniform(-15, 15), 1.0)
    img = cv2.warpAffine(np.ascontiguousarray(img), m, (side, side), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.2))
    gamma = rng.uniform(0.6, 1.6)
    img = np.clip(((img / 255.0) ** gamma) * rng.uniform(0.7, 1.3) * 255 + rng.uniform(-20, 20), 0, 255)
    if rng.random() < 0.3:
        img = img + np.random.normal(0, rng.uniform(2, 8), img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class EyeDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, train: bool):
        self.images, self.labels, self.train = images, labels, train
        self.rng = random.Random(0)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = augment(self.images[i], self.rng) if self.train else self.images[i]
        x = torch.from_numpy(preprocess_eye(img))[None]
        return x, torch.tensor(self.labels[i], dtype=torch.float32)


# ---------------------------------------------------------------- model
def conv(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class EyeNet(nn.Module):
    """~100k-parameter CNN: 32x32 grayscale eye -> logit of P(closed)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(1, 32), conv(32, 32), nn.MaxPool2d(2),     # 16x16
            conv(32, 64), conv(64, 64), nn.MaxPool2d(2),    # 8x8
            conv(64, 128), nn.MaxPool2d(2),                 # 4x4
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        out.append(torch.sigmoid(model(x.to(device))).squeeze(1).cpu())
    return torch.cat(out).numpy()


def make_loader(images, labels, ix, train, batch):
    ds = EyeDataset(images[ix], labels[ix], train)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=train, num_workers=0)


def fit(images, closed, train_ix, val_ix, args, device, verbose=True):
    """Train EyeNet; keep the epoch with the best validation ROC-AUC."""
    train_dl = make_loader(images, closed, train_ix, True, args.batch)
    val_dl = make_loader(images, closed, val_ix, False, args.batch)
    model = EyeNet().to(device)
    if verbose:
        print(f"EyeNet: {sum(p.numel() for p in model.parameters()):,} parameters, device={device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * len(train_dl))
    loss_fn = nn.BCEWithLogitsLoss()

    history, best_auc, best_state = [], -1, None
    yv = closed[val_ix]
    for epoch in range(1, args.epochs + 1):
        model.train()
        t, total = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x).squeeze(1), y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(x)
        pv = predict(model, val_dl, device)
        h = {"epoch": epoch, "train_loss": total / len(train_ix),
             "val_acc": accuracy_score(yv, pv >= 0.5), "val_auc": roc_auc_score(yv, pv)}
        history.append(h)
        if verbose:
            print(f"epoch {epoch:2d}  loss {h['train_loss']:.4f}  val_acc {h['val_acc']:.4f}  "
                  f"val_auc {h['val_auc']:.4f}  ({time.time() - t:.0f}s)")
        if h["val_auc"] > best_auc:
            best_auc, best_state = h["val_auc"], {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.to("cpu").eval(), history


def cross_validate(images, closed, meta, subjects, args, device):
    """K-fold cross-validation grouped by subject: every person is in the
    test fold exactly once and never in that fold's training data."""
    folds = [subjects[i::args.cv] for i in range(args.cv)]
    results = []
    for k, test_subj in enumerate(folds):
        rest = [s for s in subjects if s not in test_subj]
        val_subj, train_subj = rest[:4], rest[4:]
        ix = lambda ss: np.where(np.isin(meta["subject"], ss))[0]
        te = ix(test_subj)
        model, _ = fit(images, closed, ix(train_subj), ix(val_subj), args, device, verbose=False)
        pt = predict(model, make_loader(images, closed, te, False, args.batch), "cpu")
        yt = closed[te]
        p, r, f1, _ = precision_recall_fscore_support(yt, pt >= 0.5, average="binary")
        res = {"fold": k + 1, "test_subjects": test_subj, "images": int(len(te)),
               "accuracy": accuracy_score(yt, pt >= 0.5), "precision_closed": p, "recall_closed": r,
               "f1_closed": f1, "roc_auc": roc_auc_score(yt, pt)}
        results.append(res)
        print(f"fold {k + 1}/{args.cv}: {len(test_subj)} subjects, {len(te)} images  "
              f"acc {res['accuracy']:.4f}  recall {r:.4f}  auc {res['roc_auc']:.4f}")
    keys = ["accuracy", "precision_closed", "recall_closed", "f1_closed", "roc_auc"]
    summary = {k: {"mean": float(np.mean([r[k] for r in results])), "std": float(np.std([r[k] for r in results]))}
               for k in keys}
    summary["pooled_images"] = int(sum(r["images"] for r in results))
    out = {"method": f"{args.cv}-fold cross-validation grouped by subject ({len(subjects)} subjects)",
           "summary": summary, "folds": results}
    (ROOT / "docs" / "cv_metrics.json").write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(json.dumps(summary, indent=2))


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("~/.cache/driver-drowsiness/mrlEyes_2018_01").expanduser())
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cv", type=int, default=0, help="run K-fold subject-grouped cross-validation only")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

    t0 = time.time()
    images, meta = load_mrl(args.data, args.data.parent / "mrl_cache_48.npz")
    closed = (meta["eye_state"] == "0").astype(np.float32)   # label 1 = eye CLOSED
    print(f"Loaded {len(images)} images in {time.time() - t0:.0f}s")

    subjects = sorted(set(meta["subject"]))
    rng = random.Random(args.seed)
    rng.shuffle(subjects)
    split = {"test": subjects[:8], "val": subjects[8:12], "train": subjects[12:]}
    idx = {k: np.where(np.isin(meta["subject"], v))[0] for k, v in split.items()}
    for k in idx:
        print(f"{k:5s}: {len(split[k])} subjects, {len(idx[k])} images, {closed[idx[k]].mean():.1%} closed")

    if args.cv:
        return cross_validate(images, closed, meta, subjects, args, device)

    model, history = fit(images, closed, idx["train"], idx["val"], args, device)
    test_dl = make_loader(images, closed, idx["test"], False, args.batch)

    # ---- test-set evaluation on unseen subjects
    yt, pt = closed[idx["test"]], predict(model, test_dl, "cpu")
    pred = pt >= 0.5
    p, r, f1, _ = precision_recall_fscore_support(yt, pred, average="binary")
    metrics = {
        "dataset": "MRL Eye Dataset 2018 (84,898 images, 37 subjects)",
        "split": {k: {"subjects": len(v), "images": int(len(idx[k]))} for k, v in split.items()},
        "test_subjects": split["test"],
        "test": {"accuracy": accuracy_score(yt, pred), "precision_closed": p, "recall_closed": r,
                 "f1_closed": f1, "roc_auc": roc_auc_score(yt, pt),
                 "confusion_matrix [[open->open, open->closed],[closed->open, closed->closed]]":
                     confusion_matrix(yt, pred).tolist()},
        "test_accuracy_by_condition": {},
        "test_accuracy_by_subject": {},
        "history": history,
        "params": sum(p.numel() for p in model.parameters()),
    }
    tm = {k: v[idx["test"]] for k, v in meta.items()}
    names = {"glasses": {"0": "no glasses", "1": "glasses"},
             "reflections": {"0": "no reflections", "1": "low reflections", "2": "high reflections"},
             "lighting": {"0": "bad lighting", "1": "good lighting"},
             "sensor": {"01": "RealSense 640x480", "02": "IDS 1280x1024", "03": "Aptina 752x480"}}
    for field, labels in names.items():
        for code, name in labels.items():
            m = tm[field] == code
            if m.sum():
                metrics["test_accuracy_by_condition"][name] = {
                    "accuracy": accuracy_score(yt[m], pred[m]), "images": int(m.sum())}
    for s in split["test"]:
        m = tm["subject"] == s
        metrics["test_accuracy_by_subject"][s] = {"accuracy": accuracy_score(yt[m], pred[m]), "images": int(m.sum())}

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")
    print(json.dumps(metrics["test"], indent=2, default=float))
    print(json.dumps(metrics["test_accuracy_by_condition"], indent=2, default=float))
    save_plots(docs, history, yt, pt, images[idx["test"]])

    # ---- export to ONNX (run by OpenCV DNN at inference time)
    out = ROOT / "models" / "eye_state.onnx"
    dummy = torch.zeros(1, 1, EYE_SIZE, EYE_SIZE)
    torch.onnx.export(model, dummy, str(out), input_names=["eye"], output_names=["logit"],
                      dynamic_axes={"eye": {0: "n"}, "logit": {0: "n"}}, opset_version=17, dynamo=False)
    net = cv2.dnn.readNetFromONNX(str(out))
    x = np.stack([preprocess_eye(i) for i in images[idx["test"][:64]]])[:, None]
    net.setInput(x)
    diff = np.abs(net.forward().reshape(-1) - model(torch.from_numpy(x)).detach().numpy().reshape(-1)).max()
    print(f"Exported {out} ({out.stat().st_size / 1024:.0f} KB); OpenCV vs PyTorch max |diff| = {diff:.2e}")
    assert diff < 1e-3


def save_plots(docs, history, yt, pt, test_images):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    e = [h["epoch"] for h in history]
    ax[0].plot(e, [h["train_loss"] for h in history], marker="o", label="train loss")
    ax[0].set(title="Training loss / validation accuracy", xlabel="epoch", ylabel="train loss (BCE)")
    a2 = ax[0].twinx()
    a2.plot(e, [h["val_acc"] for h in history], color="tab:green", marker="s", label="val accuracy")
    a2.set_ylabel("validation accuracy (unseen subjects)", color="tab:green")
    fpr, tpr, _ = roc_curve(yt, pt)
    ax[1].plot(fpr, tpr)
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].set(title=f"ROC on unseen subjects (AUC {roc_auc_score(yt, pt):.3f})",
              xlabel="false positive rate", ylabel="true positive rate")
    cm = confusion_matrix(yt, pt >= 0.5, normalize="true")
    ax[2].imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, f"{cm[i, j]:.1%}", ha="center", va="center",
                       color="white" if cm[i, j] > 0.5 else "black", fontsize=13)
    ax[2].set(title="Confusion matrix (row-normalised)", xticks=[0, 1], yticks=[0, 1],
              xticklabels=["open", "closed"], yticklabels=["open", "closed"],
              xlabel="predicted", ylabel="actual")
    fig.tight_layout()
    fig.savefig(docs / "training_results.png", dpi=120)

    # A grid of the hardest test examples, labelled with the model's output
    err = np.abs(pt - yt)
    worst = np.argsort(err)[-16:][::-1]
    fig, axes = plt.subplots(2, 8, figsize=(13, 4.2))
    for a, i in zip(axes.ravel(), worst):
        a.imshow(test_images[i], cmap="gray")
        a.set_title(f"{'closed' if yt[i] else 'open'} / {pt[i]:.2f}", fontsize=9)
        a.axis("off")
    fig.suptitle("Hardest test images (true label / predicted P(closed))")
    fig.tight_layout()
    fig.savefig(docs / "hardest_examples.png", dpi=120)


if __name__ == "__main__":
    main()

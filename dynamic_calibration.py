"""
Calibration recordings of the 11 dynamic letters, from `web/capture_dynamic.html`.

The static calibration (`web/capture.html`, `add_calibration.py`) records a HELD
hand shape and keeps one median frame per take. A moving letter cannot be
reduced to one frame, so its calibration keeps the whole take:

    capture_dynamic.html -> "Download dataset (.zip)"
        session.json      per take: letter, signer, take number, and per frame
                          t (ms), phase (ready | sign), 21 hand landmarks,
                          33 body (pose) landmarks, all in isotropic video pixels
        videos/*.webm     the camera video of every take (not mirrored)

Put the zip in `calibration/dynamic/` (git-ignored: the videos show faces and the
repository is public). Then:

    import dynamic_calibration as dc
    T = dc.load("calibration/dynamic/dynamic_calibration_hassan_2026-12-05.zip")
    X, M = dc.to_arrays(T)                 # same 84 features as the dataset sequences
    dc.flag_suspicious(X, M)               # label check against the dataset model

Which frames are "the letter"
-----------------------------
The page records GET READY (hand down) then SIGN. A take's letter span is the
SIGN phase, trimmed to the first..last frame with a hand. Displacements are
measured from the slowest frame in the middle 60% of that span, the analogue of
the pseudo-label minimum used for the dataset (`dynamic_sequences`).

Signer IDs are stored as `user-<name>` so `splits.is_user` and
`splits.calibration_split` treat the takes exactly like the static calibration.
"""
import io
import json
import os
import zipfile

import numpy as np
import pandas as pd

import dynamic_sequences as ds
from splits import DYNAMIC_LETTERS

POSE_L_SHOULDER, POSE_R_SHOULDER = 11, 12


def load(path):
    """Takes of one session (a .zip from the capture page, or its session.json) as a list of dicts."""
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            S = json.loads(z.read("session.json").decode("utf-8"))
            names = set(z.namelist())
    else:
        with open(path, encoding="utf-8") as f:
            S = json.load(f)
        names = None
    if S.get("kind") != "dynamic_letters":
        raise ValueError(f"{path} is not a dynamic-letter session (kind={S.get('kind')!r})")
    out = []
    for t in S["takes"]:
        if t["letter"] not in DYNAMIC_LETTERS:
            raise ValueError(f"{path}: take with non-dynamic letter {t['letter']!r}")
        fr = t["frames"]
        hand = np.array([f["hand"] if f["hand"] is not None else np.full((21, 3), np.nan) for f in fr],
                        dtype=np.float32).reshape(len(fr), 21, 3)
        pose = np.array([f["pose"] if f.get("pose") is not None else np.full((33, 4), np.nan) for f in fr],
                        dtype=np.float32).reshape(len(fr), 33, 4)
        out.append({
            "session": os.path.basename(path), "date": S.get("date"),
            "signer": "user-" + t["signer"], "letter": t["letter"], "take": t["take"],
            "file": t.get("file"), "has_video": names is not None and t.get("file") in names,
            "fps": t.get("fps"), "handedness": t.get("handedness"),
            "t": np.array([f["t"] for f in fr], float),
            "phase": np.array([f.get("phase", "sign") for f in fr]),
            "hand": hand, "pose": pose,
        })
    return out


def sign_span(take):
    """(lo, hi, k0): the SIGN frames trimmed to the hand (absolute indices), and the
    reference frame as an index INTO that span (0 = frame lo)."""
    hand_ok = ~np.isnan(take["hand"][:, 0, 0])
    idx = np.where((take["phase"] == "sign") & hand_ok)[0]
    if len(idx) < 3:
        return None
    lo, hi = int(idx[0]), int(idx[-1])
    c = take["hand"][lo:hi + 1, :, :2].mean(1)
    speed = np.r_[np.inf, np.linalg.norm(np.diff(c, axis=0), axis=1)]
    a, b = int(0.2 * len(speed)), max(int(0.8 * len(speed)), int(0.2 * len(speed)) + 1)
    mid = speed[a:b]
    k0 = a + int(np.nanargmin(np.where(np.isnan(mid), np.inf, mid)))
    return lo, hi, k0


def body_relative(take, T=32):
    """(T, 6) or None: wrist and index tip relative to the shoulder midpoint, in shoulder widths,
    plus the wrist's velocity. Only recorded takes have a body; the dataset videos do not."""
    span = sign_span(take)
    if span is None:
        return None
    lo, hi, _ = span
    P, B = take["hand"][lo:hi + 1], take["pose"][lo:hi + 1]
    mid = (B[:, POSE_L_SHOULDER, :2] + B[:, POSE_R_SHOULDER, :2]) / 2
    width = np.linalg.norm(B[:, POSE_L_SHOULDER, :2] - B[:, POSE_R_SHOULDER, :2], axis=1)
    if np.isnan(width).all():
        return None
    w = float(np.nanmedian(width))
    wrist = ds._interp_nan((P[:, 0, :2] - mid) / w)
    tip = ds._interp_nan((P[:, 8, :2] - mid) / w)
    vel = np.vstack([np.zeros((1, 2)), np.diff(wrist, axis=0)])
    return ds._resample(np.hstack([wrist, tip, vel]), T).astype(np.float32)


def to_arrays(takes, T=32):
    """(X, M): (n, T, 84) features as `dynamic_sequences.sequence_features`, and one row per take."""
    X, rows = [], []
    for tk in takes:
        span = sign_span(tk)
        x = None
        if span is not None:
            lo, hi, k0 = span
            x = ds.one_sequence(tk["hand"][lo:hi + 1], k0, T)      # k0 is already span-relative
        rows.append({k: tk[k] for k in ("session", "date", "signer", "letter", "take", "file",
                                        "has_video", "fps", "handedness")}
                    | {"frames": len(tk["t"]), "sign_frames": 0 if span is None else span[1] - span[0] + 1,
                       "usable": x is not None})
        X.append(x if x is not None else np.zeros((T, ds.N_SHAPE + ds.N_MOTION), np.float32))
    return np.stack(X), pd.DataFrame(rows)


def dataset_arrays(T=32):
    """The 326 dataset sequences of the 11 letters: (X, M)."""
    P, M = ds.load()
    X, ok = ds.sequence_features(P, M, T=T)
    return X[ok], M[ok].reset_index(drop=True)


def flag_suspicious(X, M, keep_rank=3, seeds=(0, 1, 2)):
    """Score every take with a model trained on the DATASET sequences only.

    Adds `pred` (the dataset model's top letter) and `rank` (where the stated
    letter falls in its ranking, 1 = top) to a copy of M, and `suspicious` =
    rank > keep_rank. As with add_calibration.py, a flagged take means the label
    is wrong or this person's version looks like another letter; look at its
    video before keeping it. The dataset model is weak (about 44% balanced for a
    new person), so a flag is a prompt to check, not a verdict.
    """
    import dynamic_models as dm
    Xd, Md = dataset_arrays(X.shape[1])
    proba = np.mean([dm.Rocket(2000, s).fit(Xd, Md.letter.to_numpy()).predict_proba(X) for s in seeds], 0)
    classes = np.array(sorted(set(Md.letter)))
    order = np.argsort(-proba, 1)
    out = M.copy()
    out["pred"] = classes[order[:, 0]]
    out["rank"] = [int(np.where(classes[o] == l)[0][0]) + 1 for o, l in zip(order, M.letter)]
    out["suspicious"] = (out["rank"] > keep_rank) & out.usable
    return out


def extract_video(path, T=None):
    """Re-run MediaPipe Hands on a saved take video: (frames, 21, 3) isotropic pixels, NaN = no hand.

    For when the browser's landmarks need redoing (a newer model, a different
    detection size). The videos keep everything, so nothing has to be re-recorded.
    """
    import cv2
    from crop_dataset import make_detector
    from end_to_end import detect_pts
    det = make_detector()
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        got, img = cap.read()
        if not got:
            break
        pts, _ = detect_pts(det, img)
        out.append(pts if pts is not None else np.full((21, 3), np.nan, np.float32))
    cap.release()
    return np.stack(out) if out else np.zeros((0, 21, 3), np.float32)

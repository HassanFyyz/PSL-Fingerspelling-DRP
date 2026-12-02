"""
Frame sequences for the 11 dynamic (moving) letters, for time-series models.

Why this exists
---------------
The static pipeline classifies ONE held hand shape per letter
(`hold_landmarks.npy`). The 11 letters in `splits.DYNAMIC_LETTERS`
(آ ؤ ئ ج ش م ن ٹ ڑ ھ ہ) are signed with movement, so one frame cannot describe
them. This module keeps every frame around each of their pseudo-labelled holds
so a sequence model (RNN, LSTM, GRU, 1D-CNN, Transformer, ROCKET, DTW) can use
the movement.

Nothing here touches the static models or their caches. Output goes to new
files only:

    dynamic_seq_landmarks.npy   (n_letters, 2*HALF+1, 21, 3) isotropic pixels, NaN = no hand
    dynamic_seq_meta.csv        one row per letter occurrence

Window
------
Pseudo-labelling (pseudo_label.py) places each letter at a motion MINIMUM. For
a moving letter the movement sits around that minimum, between the previous
letter and the next one. So we cache a generous fixed window, the minimum
+-HALF frames (HALF = 24, about 1 s at 50 fps), and record the letter's own
span: from the midpoint with the previous letter's minimum to the midpoint with
the next one (clip edges: +-HALF). `sequence_features` cuts that span out and
resamples it to a fixed length, so the models see the letter's movement and as
little of its neighbours as possible.

Landmarks are detected the same way as `end_to_end.detect_pts`
(`[x*w, y*h, z*w]`, isotropic pixels), on every frame, read sequentially.
"""
import os

import cv2
import numpy as np
import pandas as pd

from crop_dataset import VIDEO_ROOT, make_detector
from end_to_end import detect_pts
from hand_geometry import hand_features
from splits import DYNAMIC_LETTERS

SEGMENTS_PATH = "pseudo_label_segments.csv"
OUT_PTS = "dynamic_seq_landmarks.npy"
OUT_META = "dynamic_seq_meta.csv"
HALF = 24           # frames either side of the minimum that are cached
EDGE_HALF = 20      # letter span at a clip edge (no neighbour on that side)


def letter_spans(segments_path=SEGMENTS_PATH, letters=DYNAMIC_LETTERS):
    """Segments of the chosen letters with their mid-to-mid span (absolute frames)."""
    S = pd.read_csv(segments_path).sort_values(["signer_id", "video_id", "letter_index"])
    g = S.groupby(["signer_id", "video_id"]).minimum_frame
    prev_m, next_m = g.shift(1), g.shift(-1)
    m = S.minimum_frame
    S["span_start"] = np.where(prev_m.isna(), m - EDGE_HALF, np.ceil((prev_m + m) / 2)).astype(int)
    S["span_end"] = np.where(next_m.isna(), m + EDGE_HALF, np.floor((m + next_m) / 2)).astype(int)
    S["span_start"] = np.maximum(S.span_start, m - HALF)
    S["span_end"] = np.minimum(S.span_end, m + HALF)
    S = S[S.letter.isin(letters)].reset_index(drop=True)
    S["occ"] = S.signer_id + "|" + S.video_id + "|" + S.letter_index.astype(str)
    return S


def build(out_pts=OUT_PTS, out_meta=OUT_META, video_root=VIDEO_ROOT, verbose=True):
    """Detect landmarks on every frame of every cached window and save them."""
    S = letter_spans()
    detector = make_detector()
    W = 2 * HALF + 1
    P = np.full((len(S), W, 21, 3), np.nan, np.float32)
    left = np.zeros((len(S), W), bool)
    n_frames_clip = np.zeros(len(S), int)
    for (sg, vid), grp in S.groupby(["signer_id", "video_id"], sort=True):
        cap = cv2.VideoCapture(os.path.join(video_root, sg, vid))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        want = {}
        for i, r in grp.iterrows():
            for k in range(W):
                f = r.minimum_frame - HALF + k
                if 0 <= f < n:
                    want.setdefault(f, []).append((i, k))
        last = max(want) if want else -1
        f = 0
        while f <= last:
            got, img = cap.read()
            if not got:
                break
            if f in want:
                pts, hand = detect_pts(detector, img)
                if pts is not None:
                    for i, k in want[f]:
                        P[i, k] = pts
                        left[i, k] = hand == "Left"
            f += 1
        cap.release()
        n_frames_clip[grp.index] = n
        if verbose:
            print(f"{sg} {vid}: {len(grp)} dynamic letters", flush=True)
    M = S.rename(columns={"signer_id": "signer", "video_id": "video"})
    M["clip_frames"] = n_frames_clip
    det = ~np.isnan(P[:, :, 0, 0])
    M["detected_frac"] = det.mean(1)
    M["left_frac"] = left.sum(1) / np.maximum(det.sum(1), 1)
    np.save(out_pts, P)
    M.to_csv(out_meta, index=False, encoding="utf-8")
    if verbose:
        print(f"{len(M)} occurrences, {W} frames each; hand found on {100 * det.mean():.1f}% of frames")
    return P, M


def load(pts_path=OUT_PTS, meta_path=OUT_META):
    """(P, M). Refuses to return anything but the 11 dynamic letters: the
    time-series models are trained on these letters ONLY (decision, 2 Dec)."""
    P, M = np.load(pts_path), pd.read_csv(meta_path)
    other = sorted(set(M.letter) - set(DYNAMIC_LETTERS))
    if other:
        raise ValueError(f"non-dynamic letters in {meta_path}: {other}")
    return P, M


# ─── per-frame features ──────────────────────────────────────────────────────
def frame_features(P):
    """(n, F) features of single frames. `P` is (n, 21, 3) isotropic pixels.

    74 shape features (hand_geometry: joint angles + normalised distances,
    invariant to hand size, finger length and in-plane rotation) plus 5
    orientation features the shape block deliberately throws away and a moving
    letter may need: the in-plane direction of the palm (wrist -> middle
    knuckle, as sin/cos) and the palm normal (3D unit vector).
    """
    shape = hand_features(P)
    v = P[:, 9, :2] - P[:, 0, :2]
    ang = np.arctan2(v[:, 1], v[:, 0])
    a, b = P[:, 5] - P[:, 0], P[:, 17] - P[:, 0]
    nrm = np.cross(a, b)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    return np.hstack([shape, np.sin(ang)[:, None], np.cos(ang)[:, None], nrm]).astype(np.float32)


N_SHAPE = 79      # frame_features width
N_MOTION = 5      # trajectory channels added per frame


def _interp_nan(x):
    """Fill NaN rows of (T, F) by linear interpolation in time (edges: nearest)."""
    ok = ~np.isnan(x[:, 0])
    if ok.all():
        return x
    t = np.arange(len(x))
    return np.stack([np.interp(t, t[ok], x[ok, j]) for j in range(x.shape[1])], 1)


def sequence_features(P, M, T=32, span="letter"):
    """(n, T, N_SHAPE + N_MOTION) resampled sequences, and a (n,) usable mask.

    span = "letter": the mid-to-mid span of each letter (default).
           "fixed":  the whole cached window, minimum +-HALF.
           "tight":  minimum +-8 frames (a control: little of the neighbours).
    Motion channels: hand-centre displacement from its position at the
    minimum (x, y, in palm lengths), log hand size relative to the minimum
    (a depth proxy), and frame-to-frame velocity (x, y, palm lengths / frame).
    """
    n, W = P.shape[:2]
    X = np.zeros((n, T, N_SHAPE + N_MOTION), np.float32)
    usable = np.zeros(n, bool)
    for i in range(n):
        m = int(M.minimum_frame.iloc[i])
        lo_abs, hi_abs = {
            "letter": (M.span_start.iloc[i], M.span_end.iloc[i]),
            "fixed": (m - HALF, m + HALF),
            "tight": (m - 8, m + 8),
        }[span]
        lo, hi = int(lo_abs - (m - HALF)), int(hi_abs - (m - HALF))
        lo, hi = max(lo, 0), min(hi, W - 1)
        k0 = min(max(HALF - lo, 0), hi - lo)          # index of the minimum inside the span
        out = one_sequence(P[i, lo:hi + 1], k0, T)
        if out is not None:
            X[i], usable[i] = out, True
    return X, usable


def one_sequence(seq, k0, T=32):
    """(T, N_SHAPE + N_MOTION) features of one landmark sequence, or None.

    `seq` is (L, 21, 3) isotropic pixels with NaN rows where no hand was found;
    `k0` is the reference frame that displacements are measured from. Used for
    the dataset spans (k0 = the pseudo-label minimum) and for recorded takes
    (dynamic_calibration.py), so both get identical features.
    """
    ok = ~np.isnan(seq[:, 0, 0])
    if ok.sum() < 3:
        return None
    F = np.full((len(seq), N_SHAPE), np.nan, np.float32)
    F[ok] = frame_features(seq[ok])
    centre = np.full((len(seq), 2), np.nan, np.float32)
    centre[ok] = seq[ok][:, :, :2].mean(1)
    size = np.full((len(seq), 1), np.nan, np.float32)
    size[ok, 0] = np.linalg.norm(seq[ok][:, 9, :2] - seq[ok][:, 0, :2], axis=1)
    F, centre, size = _interp_nan(F), _interp_nan(centre), _interp_nan(size)
    palm = max(float(np.median(size)), 1e-3)
    disp = (centre - centre[k0]) / palm
    logs = np.log(np.maximum(size, 1e-3) / max(float(size[k0, 0]), 1e-3))
    vel = np.vstack([np.zeros((1, 2)), np.diff(centre, axis=0)]) / palm
    full = np.hstack([F, disp, logs, vel])
    src = np.linspace(0, len(full) - 1, T)
    return np.stack([np.interp(src, np.arange(len(full)), full[:, j]) for j in range(full.shape[1])], 1)


# ─── richer movement channels (dynamic_movement.ipynb) ──────────────────────
def _bounds(M, i, span, W):
    """Index range [lo, hi] of the chosen span inside the cached window."""
    m = int(M.minimum_frame.iloc[i])
    lo_abs, hi_abs = {"letter": (M.span_start.iloc[i], M.span_end.iloc[i]),
                      "fixed": (m - HALF, m + HALF), "tight": (m - 8, m + 8)}[span]
    return max(int(lo_abs - (m - HALF)), 0), min(int(hi_abs - (m - HALF)), W - 1)


def _resample(full, T):
    src = np.linspace(0, len(full) - 1, T)
    return np.stack([np.interp(src, np.arange(len(full)), full[:, j]) for j in range(full.shape[1])], 1)


TIP_POINTS = {"wrist": 0, "thumb": 4, "index": 8, "middle": 12, "pinky": 20}
N_TIPS = 6 * len(TIP_POINTS) + 2 + 1


def tip_trajectories(P, M, T=32, span="letter"):
    """(n, T, N_TIPS) movement channels from the cropped videos.

    For the wrist and four fingertips: displacement from their own position at
    the letter's minimum (x, y), velocity (x, y) and acceleration magnitude
    plus speed, all in palm lengths. Plus the in-plane rotation of the palm
    relative to the minimum (sin, cos) and log hand size relative to the
    minimum (towards / away from the camera). Fingertips show movements the
    hand centre hides: a finger drawing a curve, a wrist twist, a flick.
    """
    n, W = P.shape[:2]
    X = np.zeros((n, T, N_TIPS), np.float32)
    for i in range(n):
        lo, hi = _bounds(M, i, span, W)
        seq = P[i, lo:hi + 1]
        ok = ~np.isnan(seq[:, 0, 0])
        if ok.sum() < 3:
            continue
        k0 = min(max(HALF - lo, 0), len(seq) - 1)
        filled = _interp_nan(seq.reshape(len(seq), -1)).reshape(seq.shape)
        palm_len = np.linalg.norm(filled[:, 9, :2] - filled[:, 0, :2], axis=1)
        palm = max(float(np.median(palm_len)), 1e-3)
        chans = []
        for j in TIP_POINTS.values():
            p = filled[:, j, :2]
            v = np.vstack([np.zeros((1, 2)), np.diff(p, axis=0)])
            a = np.vstack([np.zeros((1, 2)), np.diff(v, axis=0)])
            chans += [(p - p[k0]) / palm, v / palm, np.linalg.norm(v, axis=1, keepdims=True) / palm,
                      np.linalg.norm(a, axis=1, keepdims=True) / palm]
        d = filled[:, 9, :2] - filled[:, 0, :2]
        ang = np.arctan2(d[:, 1], d[:, 0]) - np.arctan2(d[k0, 1], d[k0, 0])
        chans += [np.sin(ang)[:, None], np.cos(ang)[:, None],
                  np.log(np.maximum(palm_len, 1e-3) / max(palm_len[k0], 1e-3))[:, None]]
        X[i] = _resample(np.hstack(chans), T)
    return X


N_FULL = 5


def fullframe_trajectories(M, T=32, span="letter", csv_path="hand_keypoints_features.csv"):
    """(n, T, N_FULL) hand movement in the ORIGINAL full video frame.

    From the dataset's own keypoints (`hand_keypoints_features.csv`), which are
    normalised by the uncropped 16:9 frame, so x is rescaled by 16/9 to make the
    units isotropic. Wrist displacement from the minimum and velocity (palm
    lengths), and log palm length relative to the minimum. Frames where that
    file found no hand are interpolated.

    Caveat (checked 3 Dec): on windows with clear movement these wrist paths
    agree only weakly with the cropped-video landmarks (median r = 0.24 at
    lag 0), so the two sources do not describe the same motion exactly.
    """
    K = pd.read_csv(csv_path, usecols=["signer_id", "video_id", "frame_id", "hand_detected",
                                       "kp0_x", "kp0_y", "kp9_x", "kp9_y"])
    K = K.set_index(["signer_id", "video_id", "frame_id"]).sort_index()
    X = np.zeros((len(M), T, N_FULL), np.float32)
    ok_rows = np.zeros(len(M), bool)
    for i in range(len(M)):
        r = M.iloc[i]
        lo, hi = _bounds(M, i, span, 2 * HALF + 1)
        frames = np.arange(lo, hi + 1) + int(r.minimum_frame) - HALF
        try:
            k = K.loc[(r.signer, r.video)].reindex(frames)
        except KeyError:
            continue
        det = (k.hand_detected.values == 1)
        if det.sum() < 3:
            continue
        ok_rows[i] = True
        w = np.c_[k.kp0_x.values * 16 / 9, k.kp0_y.values].astype(float)
        mcp = np.c_[k.kp9_x.values * 16 / 9, k.kp9_y.values].astype(float)
        w[~det], mcp[~det] = np.nan, np.nan
        w, mcp = _interp_nan(w), _interp_nan(mcp)
        pl = np.linalg.norm(mcp - w, axis=1)
        palm = max(float(np.median(pl)), 1e-6)
        k0 = min(max(HALF - lo, 0), len(w) - 1)
        v = np.vstack([np.zeros((1, 2)), np.diff(w, axis=0)])
        full = np.hstack([(w - w[k0]) / palm, v / palm,
                          np.log(np.maximum(pl, 1e-6) / max(pl[k0], 1e-6))[:, None]])
        X[i] = _resample(full, T)
    return X, ok_rows


if __name__ == "__main__":
    build()

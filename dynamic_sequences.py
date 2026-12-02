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


if __name__ == "__main__":
    build()

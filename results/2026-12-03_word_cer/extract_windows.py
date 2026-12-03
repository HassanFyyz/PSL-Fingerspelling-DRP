"""
Step 2 data: landmarks on EVERY frame of each hold window (11 frames centred on
the motion minimum Algorithm 2 found), for the clips of the 10 fully static
words. Same detector and coordinates as freeseg_landmarks.npy.
    python results/2026-12-03_word_cer/extract_windows.py <video_root>
writes scratch/hold_windows.npz (not committed: derived from the dataset).
"""
import os, sys, json
import cv2, numpy as np, pandas as pd
sys.path.insert(0, ".")
import end_to_end as e2e
from crop_dataset import make_detector
from sofi_dynamic import DEFAULT_SEG_LEN
from splits import DYNAMIC_LETTERS

root = sys.argv[1]
lex = json.load(open("word_letter_mapping.json", encoding="utf-8"))
spell = e2e._data()["spell"]
MF = pd.read_csv("freeseg_meta.csv")
MF = MF[MF.detected == 1].reset_index()
MF = MF[[not set(lex[spell[(s, v)]]) & set(DYNAMIC_LETTERS) for s, v in zip(MF.signer, MF.video)]]
det = make_detector()
half = DEFAULT_SEG_LEN // 2
P, hold_id, off = [], [], []
check = []
for (s, v), g in MF.groupby(["signer", "video"], sort=False):
    cap = cv2.VideoCapture(os.path.join(root, s, v))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for r in g.itertuples():
        for o in range(-half, half + 1):
            f = r.frame + o
            if not 0 <= f < n:
                continue
            img = e2e.read_frame(cap, f)
            if img is None:
                continue
            pts, _ = e2e.detect_pts(det, img)
            if pts is None:
                continue
            P.append(pts); hold_id.append(r.index); off.append(o)
            if f == r.frame_used:
                check.append((r.index, pts))
    cap.release()
cached = np.load("freeseg_landmarks.npy")
err = [np.abs(cached[i] - p).max() for i, p in check]
print(f"{len(set(hold_id))} holds, {len(P)} frames; re-detected cached frame matches "
      f"cache: median max-diff {np.median(err):.3f} px over {len(err)} holds", file=sys.stderr)
os.makedirs("scratch", exist_ok=True)
np.savez("scratch/hold_windows.npz", P=np.array(P), hold=np.array(hold_id), off=np.array(off))

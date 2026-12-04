"""
Landmarks on every frame of the 47 videos of the 10 fully static words, for the
papers' frame-run rule (a letter counts if predicted K frames in a row).
    python results/2026-12-03_word_cer/extract_all_frames.py <video_root>
writes scratch/all_frames.npz (not committed).
"""
import os, sys, json
import cv2, numpy as np, pandas as pd
sys.path.insert(0, ".")
import end_to_end as e2e
from crop_dataset import make_detector
from splits import DYNAMIC_LETTERS

root = sys.argv[1]
lex = json.load(open("word_letter_mapping.json", encoding="utf-8"))
spell = e2e._data()["spell"]
MF = pd.read_csv("freeseg_meta.csv")
clips = sorted({(s, v) for s, v in zip(MF.signer, MF.video)
                if not set(lex[spell[(s, v)]]) & set(DYNAMIC_LETTERS)})
det = make_detector()
P, cs, fr = [], [], []
for c, (s, v) in enumerate(clips):
    cap = cv2.VideoCapture(os.path.join(root, s, v))
    f = 0
    while True:
        got, img = cap.read()
        if not got:
            break
        pts, _ = e2e.detect_pts(det, img)
        if pts is not None:
            P.append(pts); cs.append(c); fr.append(f)
        f += 1
    cap.release()
print(f"{len(clips)} videos, {len(P)} frames with a hand", file=sys.stderr)
np.savez("scratch/all_frames.npz", P=np.array(P), clip=np.array(cs), frame=np.array(fr),
         signer=np.array([s for s, _ in clips]), video=np.array([v for _, v in clips]))

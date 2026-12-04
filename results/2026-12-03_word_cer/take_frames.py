"""
Step 2 training data: several frames from every webcam take already in
hold_meta.csv (which keeps one median frame per take). Frames from the middle
60% of the take (the settled part, as add_calibration.pick_frames), up to N
evenly spaced. The class fellow's file is never read.
    python results/2026-12-03_word_cer/take_frames.py N
writes scratch/take_frames.npz (signer, letter, take key, landmarks).
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from add_calibration import load_takes, pick_frames

N = int(sys.argv[1])
U = "/mnt/user-data/uploads"
FILES = {"user-hassan": f"{U}/PSL-Fingerspelling-DRP/calibration/calibration_2026-10-22.json",
         "user-hassan-session2": f"{U}/PSL-Fingerspelling-DRP/calibration/calibration_2026-10-26.json",
         "user-hassan-session3": f"{U}/PSL-Fingerspelling-DRP/calibration/calibration_2026-11-11.json",
         "user-hassan-session4": f"{U}/PSL-Fingerspelling-DRP/calibration/calibration_2026-11-12.json",
         "user-mixed-abdullah-hassan-2026-11-13": f"{U}/PSL-Fingerspelling-DRP/calibration/calibration_2026-11-13.json",
         "user-affan-2026-12-01": f"{U}/calibration_2026-12-01_affan.json",
         "user-remu-2026-12-01": f"{U}/calibration_2026-12-01_remu.json",
         "user-abdullah-2026-12-02": f"{U}/c8dc2f31-calibration_2026-12-02_abdullah_iqbal.json"}
PH, MH = np.load("hold_landmarks.npy"), pd.read_csv("hold_meta.csv")
P, sg, let, key, diffs = [], [], [], [], []
for signer, path in FILES.items():
    takes, _ = load_takes(path)
    by = {f"calib_{t['letter']}_{t['take']}": t for t in takes}
    rows = MH.index[MH.signer == signer]
    for i in rows:
        t = by[MH.video[i]]
        diffs.append(np.abs(t["pts"][len(t["pts"]) // 2] - PH[i]).max())
        fr = pick_frames(t["pts"], N)
        P.append(fr); sg += [signer] * len(fr); let += [MH.letter[i]] * len(fr)
        key += [f"{signer}|{MH.video[i]}"] * len(fr)
P = np.concatenate(P)
print(f"{len(set(key))} takes, {len(P)} frames; median frame matches hold_landmarks: "
      f"max diff {max(diffs):.4f}", file=sys.stderr)
os.makedirs("scratch", exist_ok=True)
np.savez("scratch/take_frames.npz", P=P, signer=np.array(sg), letter=np.array(let), key=np.array(key))

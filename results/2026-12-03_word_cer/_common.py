"""Shared set-up for run.py and step2.py (data, cleaning, training rows)."""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, ".")
import end_to_end as e2e, evaluation as ev, word_decode as wd, flag_sheets
import export_geometry_model as egm
from hand_geometry import hand_features
from splits import DYNAMIC_LETTERS

OUT = os.path.dirname(os.path.abspath(__file__))
DYN = set(DYNAMIC_LETTERS)
FINGERS = [(0, 9), (2, 4), (5, 8), (9, 12), (13, 16), (17, 20)]


def updown(P):
    v = np.stack([P[:, b, :2] - P[:, a, :2] for a, b in FINGERS], 1)
    return v[..., 1] / np.maximum(np.linalg.norm(v, axis=-1), 1e-9)


def feats(P, ud):
    F = hand_features(P)
    return np.hstack([F, updown(P)]) if ud else F


def edits(a, b):
    D = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, D[0] = D[0], i
        for j, z in enumerate(b, 1):
            prev, D[j] = D[j], min(D[j] + 1, D[j - 1] + 1, prev + (x != z))
    return D[-1]


# ---- data -----------------------------------------------------------------
lex = e2e._data()["lex"]
spell = e2e._data()["spell"]
PH, MH = np.load("hold_landmarks.npy"), pd.read_csv("hold_meta.csv")
PF, MF = np.load("freeseg_landmarks.npy"), pd.read_csv("freeseg_meta.csv")
user = MH.signer.str.startswith("user-").to_numpy()
static = ~MH.letter.isin(DYNAMIC_LETTERS).to_numpy()
MH["word"] = [spell.get((s, v), "") for s, v in zip(MH.signer, MH.video)]
occ = MH.occ.to_numpy()

import image_dataset
PK, MK = image_dataset.load_usable()
kst = ~MK.letter.isin(DYNAMIC_LETTERS).to_numpy()
PK, yK = PK[kst], MK.letter.to_numpy()[kst]

# cleaning: same rule as the shipped --clean-sheets, judge per config
FT = hand_features(PH[user & static]); yT = MH.letter.to_numpy()[user & static]
drops = {"T": flag_sheets.drop_for_export(FT, yT),
         "T+K": flag_sheets.drop_for_export(np.vstack([FT, hand_features(PK)]), np.concatenate([yT, yK]))}
sheet = ~user & static
print({k: f"{len(v)} of {int(sheet.sum())} video holds dropped" for k, v in drops.items()}, file=sys.stderr)

clips = sorted({(s, v) for s, v in zip(MF.signer, MF.video)})
fok = MF.detected.to_numpy() == 1


def train_rows(cfg, word):
    """(P, y) for a config; sheets leave out every video of `word`."""
    Ps, ys = [PH[user & static]], [MH.letter.to_numpy()[user & static]]
    if "K" in cfg:
        Ps.append(PK); ys.append(yK)
    if "S" in cfg:
        dr = drops["T+K" if "K" in cfg else "T"]
        keep = sheet & (MH.word.to_numpy() != word) & ~np.isin(occ, list(dr))
        Ps.append(PH[keep]); ys.append(MH.letter.to_numpy()[keep])
    return np.concatenate(Ps), np.concatenate(ys)



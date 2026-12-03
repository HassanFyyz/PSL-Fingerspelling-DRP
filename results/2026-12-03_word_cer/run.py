"""
Word-level 1 - CER on the PSL-CFRT videos, the metric of the group's papers
(3 Dec 2026). Steps 1, 3 and 4 of the plan; step 2 (averaging every frame of a
hold) needs the videos and is not here.

Test clips: the 218 PSL-CFRT clips with cached holds. The headline subset is
the 47 clips of the 10 words made only of static letters; on all 218 clips a
dynamic letter can never be output, so it always counts as an error.

Holds (step 1)
  free     found unaided by SOFI Algorithm 2 (freeseg_landmarks.npy)
  oracle   the pseudo-labelled holds: one per letter, boundaries known

Letter model: the shipped SVM recipe, 30 static letters, trained on
  T     our webcam takes only (none of the five PSL-CFRT signers)
  T+K   + Kamran's images (key frames of PSL-CFRT: same signers, maybe the
        same videos -- as in the papers' own 70:30 frame split)
  T+S   + cleaned video holds of the PSL-CFRT signers (step 3), leaving out
        every video of the test word (all signers): the model never sees the word
  T+K+S both
  Cleaning judge: our takes only for T+S; takes + Kamran for T+K+S.

Features (step 4): the 74 hand-geometry numbers, or those + 6 up/down numbers
(vertical direction of the palm and of each finger, mirror-invariant).

Read-outs
  raw      best letter per hold, no word list (like the papers' YOLO)
  decoded  top word of the 54-word list; browser settings fixed in advance
           (vote share, ins 0, dele -0.5, no prior, dynamic letters as slots)
CER = edit distance / N, with N = true length (ICIT 2026 paper) and
N = max(true, output) (PSL-CFRT paper). Front = signers 1-3, tilted = 4-5
(PSL-CFRT: each signer filmed from one angle). Nothing is tuned on test clips.

    PSL_KAMRAN_DIR=~/Desktop/train python results/2026-12-03_word_cer/run.py
"""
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


rows = []
for cfg in ("T", "T+K", "T+S", "T+K+S"):
    for ud in (False, True):
        cache = {}
        for s, v in clips:
            word = spell[(s, v)]
            key = word if "S" in cfg else ""
            if key not in cache:
                P, y = train_rows(cfg, word)
                cache[key] = ev.svm().fit(feats(P, ud), y)
            m = cache[key]
            classes = list(m.classes_)
            truth = lex[word]
            for holds in ("free", "oracle"):
                if holds == "free":
                    idx = np.where((MF.signer == s).to_numpy() & (MF.video == v).to_numpy() & fok)[0]
                    Pq = PF[idx]
                else:
                    idx = np.where((MH.signer == s).to_numpy() & (MH.video == v).to_numpy())[0]
                    Pq = PH[idx]
                S = wd.vote_share(m, feats(Pq, ud)) if len(Pq) else np.zeros((0, len(classes)))
                raw = [classes[i] for i in S.argmax(1)] if len(S) else []
                ranked = wd.decode_aligned(S, classes, lex, None, ins=0.0, dele=-0.5,
                                           wild_letters=DYNAMIC_LETTERS) if len(S) else []
                dec = lex.get(ranked[0], []) if ranked else []
                rows.append({"model": cfg, "updown": ud, "holds": holds, "signer": s, "video": v,
                             "word": word, "static_word": not set(truth) & DYN, "n": len(truth),
                             "raw_len": len(raw), "dec_len": len(dec),
                             "raw_ed": edits(raw, truth), "dec_ed": edits(dec, truth),
                             "word_right": int(ranked[:1] == [word]), "raw": " ".join(raw)})
        print(cfg, "updown" if ud else "base", "done", file=sys.stderr)

t = pd.DataFrame(rows)
t["view"] = np.where(t.signer.str[:7].isin(["signer4", "signer5"]), "tilted", "front")
t.to_csv(os.path.join(OUT, "per_clip.csv"), index=False)


def acc(g, ed, ln):
    a = 100 * (1 - g[ed].sum() / g.n.sum())
    b = 100 * (1 - g[ed].sum() / np.maximum(g.n, g[ln]).sum())
    return round(a, 1), round(b, 1)


out = []
for (cfg, ud, holds), g in t.groupby(["model", "updown", "holds"], sort=False):
    for subset, h in (("10 static words", g[g.static_word]), ("all 54 words", g)):
        for view, x in (("all", h), ("front", h[h.view == "front"]), ("tilted", h[h.view == "tilted"])):
            r1, r2 = acc(x, "raw_ed", "raw_len")
            d1, d2 = acc(x, "dec_ed", "dec_len")
            out.append({"model": cfg, "features": "74+updown" if ud else "74", "holds": holds,
                        "words": subset, "view": view, "clips": len(x),
                        "raw 1-CER % (N=true)": r1, "raw 1-CER % (N=max)": r2,
                        "decoded 1-CER % (N=true)": d1, "decoded 1-CER % (N=max)": d2,
                        "word right %": round(100 * x.word_right.mean(), 1)})
out = pd.DataFrame(out)
out.to_csv(os.path.join(OUT, "summary.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(out[out.view == "all"].to_string(index=False))

"""
Phase 2: new signers and a different day (recorded 1-2 Dec 2026).

Test groups (30 static letters, one row per take):
  Affan, Remu   friends, 10 takes per letter, never in any model's training
  Abdullah 2 Dec  5 takes per letter, a different day from the 13 Nov session

Training sets (as shipped on 23 Nov, #32):
  public    our calibration takes up to 23 Nov + the sheet pictures that pass the label
            check (judge: Kamran + those takes)            export_geometry_model.py --clean-sheets
  private   Kamran's images + our calibration takes up to 23 Nov, no sheets
                                                            --with-kamran --no-video
  kamran    Kamran's images only (Abdullah's hand is not in it)
  old public  all sheets + our takes (the model before 23 Nov), for reference

Tests, defined before the first run:
  1. stranger: each friend tested with public / private / kamran / old public, and
     private + the OTHER friend (does adding people help?)
  2. different day: Abdullah 2 Dec tested with private (his 13 Nov takes inside) and
     kamran (his hand not inside)
  3. calibration amount: private + k takes per letter of the friend (their first k),
     tested on the same friend's last 5 takes; k = 0, 1, 3, 5
Models: the shipped SVM recipe and ExtraTrees (models.py), seed 0.

    PSL_KAMRAN_DIR=~/Desktop/train python phase2_eval.py
"""
import os

import numpy as np
import pandas as pd

import image_dataset
import models
from flag_sheets import drop_for_export
from hand_geometry import hand_features
from splits import DYNAMIC_LETTERS

OUT = os.path.join("results", "2026-12-02_new_signers")
NEW = {"Affan": "user-affan-2026-12-01", "Remu": "user-remu-2026-12-01",
       "Abdullah 2 Dec": "user-abdullah-2026-12-02"}
MODELS = {"SVM": models.svm, "ExtraTrees": models.extra_trees}


def data():
    P = np.load("hold_landmarks.npy")
    M = pd.read_csv("hold_meta.csv")
    st = ~M.letter.isin(DYNAMIC_LETTERS).to_numpy()
    P, M = P[st], M[st].reset_index(drop=True)
    F, y = hand_features(P), M.letter.to_numpy()
    cal = M.signer.str.startswith("user-").to_numpy()
    new = M.signer.isin(NEW.values()).to_numpy()
    G = {"S": (~cal), "C": cal & ~new}
    for name, sid in NEW.items():
        G[name] = (M.signer == sid).to_numpy()
    take = np.where(cal, pd.to_numeric(M.video.str.rsplit("_", n=1).str[-1], errors="coerce"), -1)
    take = np.nan_to_num(take, nan=-1).astype(int)                     # calib_<letter>_<take>
    PK, MK = image_dataset.load_usable()
    sk = ~MK.letter.isin(DYNAMIC_LETTERS).to_numpy()
    FK, yK = hand_features(PK[sk]), MK.letter.to_numpy()[sk]
    return F, y, M, G, take, FK, yK


def main():
    os.makedirs(OUT, exist_ok=True)
    F, y, M, G, take, FK, yK = data()
    occ = M.occ.to_numpy()
    # the sheet rows' occ is "signer|video|pos": rebuild the cleaned mask from it
    # same row order as export_geometry_model._sheet_drops (our takes, then Kamran's), so the
    # flags, and the public model, are exactly the shipped ones
    drops = drop_for_export(np.vstack([F[G["C"]], FK]), np.concatenate([y[G["C"]], yK]))
    G["S clean"] = G["S"] & ~np.isin(occ, list(drops))
    print({k: int(v.sum()) for k, v in G.items()}, "| Kamran", len(yK))

    def train(parts, extra=None):
        Fs = [F[G[p]] for p in parts if p != "K"] + ([FK] if "K" in parts else [])
        ys = [y[G[p]] for p in parts if p != "K"] + ([yK] if "K" in parts else [])
        if extra is not None:
            Fs.append(F[extra]); ys.append(y[extra])
        return np.vstack(Fs), np.concatenate(ys)

    recipes = {"public": ["C", "S clean"], "private": ["C", "K"], "kamran only": ["K"],
               "old public (all sheets)": ["C", "S"]}
    rows, per_letter = [], {}
    # 1 and 2: each new group as the test
    for test in NEW:
        te = G[test]
        plan = dict(recipes)
        if test in ("Affan", "Remu"):
            other = "Remu" if test == "Affan" else "Affan"
            plan[f"private + {other}"] = ["C", "K", other]
        for rname, parts in plan.items():
            Ftr, ytr = train(parts)
            for mname, make in MODELS.items():
                p = make(0).fit(Ftr, ytr).predict(F[te])
                rows.append({"test": test, "model": rname, "type": mname, "train rows": len(ytr),
                             "test takes": int(te.sum()), "accuracy %": 100 * (p == y[te]).mean()})
                per_letter[(test, rname, mname)] = pd.Series(p == y[te]).groupby(y[te]).mean()
    T = pd.DataFrame(rows)
    # 3: calibration amount, friends only
    cal_rows = []
    for test in ("Affan", "Remu"):
        g = G[test]
        te = g & (take >= 5)
        for k in (0, 1, 3, 5):
            extra = g & (take < k)
            Ftr, ytr = train(["C", "K"], extra)
            for mname, make in MODELS.items():
                p = make(0).fit(Ftr, ytr).predict(F[te])
                cal_rows.append({"test": test, "own takes per letter": k, "type": mname,
                                 "test takes": int(te.sum()), "accuracy %": 100 * (p == y[te]).mean()})
    K = pd.DataFrame(cal_rows)
    R = pd.DataFrame({f"{t} | {r} | {m}": v for (t, r, m), v in per_letter.items()}).round(2)

    pd.set_option("display.width", 200)
    print(T.pivot_table(index="model", columns=["test", "type"], values="accuracy %").round(1).to_string())
    print(K.pivot_table(index="own takes per letter", columns=["test", "type"], values="accuracy %").round(1).to_string())
    T.round(2).to_csv(os.path.join(OUT, "scores.csv"), index=False)
    K.round(2).to_csv(os.path.join(OUT, "calibration_amount.csv"), index=False)
    R.to_csv(os.path.join(OUT, "per_letter.csv"))
    return T, K, R


if __name__ == "__main__":
    main()

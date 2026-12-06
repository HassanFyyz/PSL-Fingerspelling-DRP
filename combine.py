"""
TEST BRANCH ONLY: what happens when the static and dynamic letter models are combined.

Asked for on 7 Dec 2026, before reporting to the supervisor. The two models stay
as they are:
    static  -- Abdullah's recipe: ExtraTrees (or SVM) on the hold frame's 74
               geometry features, trained on the 29 static letters of the dataset
    dynamic -- the timed-capture model: ROCKET on a 1 s window of every frame,
               trained on the 11 dynamic letters only
and a ROUTER decides, for each letter occurrence, which one answers.

Every letter occurrence therefore needs its 1 s window, static letters
included. `build_static_windows` extracts them exactly as
`dynamic_sequences.build` did for the dynamic letters (MediaPipe on every frame,
minimum +-24), into git-ignored local caches:

    static_seq_landmarks.npy   (n, 49, 21, 3)
    static_seq_meta.csv

The static windows are used only by the router (moving vs static) and as test
inputs; the dynamic letter model is still trained on the 11 dynamic letters only.
"""
import os

import cv2
import numpy as np
import pandas as pd

import dynamic_sequences as ds
from crop_dataset import VIDEO_ROOT, make_detector
from end_to_end import detect_pts
from splits import DYNAMIC_LETTERS

OUT_PTS = "static_seq_landmarks.npy"
OUT_META = "static_seq_meta.csv"


def static_letters(segments_path=ds.SEGMENTS_PATH):
    return tuple(sorted(set(pd.read_csv(segments_path).letter) - set(DYNAMIC_LETTERS)))


def build_static_windows(out_pts=OUT_PTS, out_meta=OUT_META, video_root=VIDEO_ROOT, verbose=True):
    S = ds.letter_spans(letters=static_letters())
    detector = make_detector()
    W = 2 * ds.HALF + 1
    P = np.full((len(S), W, 21, 3), np.nan, np.float32)
    for (sg, vid), grp in S.groupby(["signer_id", "video_id"], sort=True):
        cap = cv2.VideoCapture(os.path.join(video_root, sg, vid))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        want = {}
        for i, r in grp.iterrows():
            for k in range(W):
                f = r.minimum_frame - ds.HALF + k
                if 0 <= f < n:
                    want.setdefault(f, []).append((i, k))
        last, f = (max(want) if want else -1), 0
        while f <= last:
            got, img = cap.read()
            if not got:
                break
            if f in want:
                pts, _ = detect_pts(detector, img)
                if pts is not None:
                    for i, k in want[f]:
                        P[i, k] = pts
            f += 1
        cap.release()
        if verbose:
            print(f"{sg} {vid}: {len(grp)} static letters", flush=True)
    M = S.rename(columns={"signer_id": "signer", "video_id": "video"})
    M["detected_frac"] = (~np.isnan(P[:, :, 0, 0])).mean(1)
    np.save(out_pts, P)
    M.to_csv(out_meta, index=False, encoding="utf-8")
    if verbose:
        print(f"{len(M)} static occurrences; hand found on {100 * M.detected_frac.mean():.1f}% of frames")
    return P, M


def load_all():
    """(P, M) for every letter occurrence: dynamic windows then static windows, with a `dynamic` column."""
    Pd, Md = ds.load()
    Ps, Ms = np.load(OUT_PTS), pd.read_csv(OUT_META)
    Md, Ms = Md.assign(dynamic=True), Ms.assign(dynamic=False)
    cols = [c for c in Md.columns if c in Ms.columns]
    return np.concatenate([Pd, Ps]), pd.concat([Md[cols], Ms[cols]], ignore_index=True)



# ─── combination test ────────────────────────────────────────────────────────
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class CalibratedRocket:
    """ROCKET whose ridge scores are turned into probabilities with one temperature.

    The ridge classifier's scores are not probabilities, and the soft combination
    and the word decoder need probabilities. The temperature is fitted on
    out-of-fold scores INSIDE the training signers (each training signer held out
    in turn), so the test signer never influences it.
    """

    def __init__(self, seed=0, n_kernels=2000):
        self.seed, self.n_kernels = seed, n_kernels

    def _scores(self, m, X):
        return m.model.decision_function(m.transform(X)) if len(m.classes_) > 2 else \
            np.c_[-m.model.decision_function(m.transform(X)), m.model.decision_function(m.transform(X))]

    def fit(self, X, y, groups):
        import dynamic_models as dm
        from scipy.optimize import minimize_scalar
        self.classes_ = np.array(sorted(set(y)))
        oof, yy = [], []
        for g in sorted(set(groups)):
            tr, te = groups != g, groups == g
            if len(set(y[tr])) < len(self.classes_):
                continue
            m = dm.Rocket(self.n_kernels, self.seed).fit(X[tr], y[tr])
            oof.append(self._scores(m, X[te])); yy.append(y[te])
        S, Y = np.concatenate(oof), np.searchsorted(self.classes_, np.concatenate(yy))
        nll = lambda t: -np.log(np.maximum(softmax(S * t)[np.arange(len(Y)), Y], 1e-12)).mean()
        self.T_ = minimize_scalar(nll, bounds=(0.01, 100), method="bounded").x
        self.m = dm.Rocket(self.n_kernels, self.seed).fit(X, y)
        return self

    def predict_proba(self, X):
        return softmax(self._scores(self.m, X) * self.T_)


def letter_probs(Xw, HF, y, sg, dyn, seed=0, static_model="et"):
    """Held-out letter probabilities (n, 40) for every system, one signer held out at a time.

    Xw   (n, T, C) 1 s window features    HF  (n, 74) hold-frame geometry features
    y    letters                          sg  signers      dyn  bool, letter is dynamic
    Returns (classes, {system: (n, 40) probabilities}, router P(dynamic) (n,)).
    """
    import models
    from splits import signer_rotations
    classes = np.array(sorted(set(y)))
    D = np.isin(classes, list(DYNAMIC_LETTERS))
    out = {k: np.zeros((len(y), len(classes))) for k in
           ["single static model, 40 letters", "static model only (29 letters)",
            "combined, perfect router", "combined, learned router (hard)",
            "combined, learned router (soft)", "one ROCKET for all 40 letters"]}
    router_p = np.zeros(len(y))
    mk = (lambda: models.extra_trees(seed)) if static_model == "et" else (lambda: models.svm(seed))
    for train, val, test in signer_rotations(sg):
        tr, te = np.isin(sg, train + [val]), sg == test
        idx = lambda m: np.searchsorted(classes, m.classes_)
        # before the split: one static model on all 40 letters
        m40 = mk().fit(HF[tr], y[tr])
        out["single static model, 40 letters"][np.ix_(te, idx(m40))] = m40.predict_proba(HF[te])
        # Abdullah's static model: 29 static letters only
        ms = mk().fit(HF[tr & ~dyn], y[tr & ~dyn])
        Ps = np.zeros((te.sum(), len(classes))); Ps[:, idx(ms)] = ms.predict_proba(HF[te])
        out["static model only (29 letters)"][te] = Ps
        # the dynamic model: ROCKET on the window, 11 dynamic letters only
        md = CalibratedRocket(seed).fit(Xw[tr & dyn], y[tr & dyn], sg[tr & dyn])
        Pd = np.zeros((te.sum(), len(classes))); Pd[:, idx(md)] = md.predict_proba(Xw[te])
        # router: moving vs static, ROCKET on the window, trained on every letter of the training signers
        mr = CalibratedRocket(seed).fit(Xw[tr], np.where(dyn[tr], "dynamic", "static"), sg[tr])
        r = mr.predict_proba(Xw[te])[:, list(mr.classes_).index("dynamic")]
        router_p[te] = r
        out["combined, perfect router"][te] = np.where(dyn[te][:, None], Pd, Ps)
        out["combined, learned router (hard)"][te] = np.where((r > 0.5)[:, None], Pd, Ps)
        out["combined, learned router (soft)"][te] = r[:, None] * Pd + (1 - r)[:, None] * Ps
        # one sequence model for everything (to check whether keeping them separate helps)
        ma = CalibratedRocket(seed).fit(Xw[tr], y[tr], sg[tr])
        out["one ROCKET for all 40 letters"][np.ix_(te, idx(ma))] = ma.predict_proba(Xw[te])
        print(f"fold {test} done", flush=True)
    return classes, out, router_p



def combined_with_static(Xw, HF, y, sg, dyn, static_systems, seed=0):
    """Held-out probabilities when the dynamic model and router are combined with each static system.

    static_systems  {name: fit(train_mask) -> fitted model with classes_ / predict_proba(HF)}
                    A static model may have classes the dataset test never contains (ء);
                    those columns are dropped and the rest renormalised.
    Returns (classes, {system: (n, 40) probabilities}, router P(dynamic)).
    The dynamic model (ROCKET, 11 letters) and the router are trained once per fold and
    shared by every static system, so only the static part differs between rows.
    """
    from splits import signer_rotations
    classes = np.array(sorted(set(y)))
    out, router_p = {}, np.zeros(len(y))
    for name in static_systems:
        for kind in ("static model only", "combined, perfect router", "combined, learned router (hard)",
                     "combined, learned router (soft)"):
            out[f"{name} | {kind}"] = np.zeros((len(y), len(classes)))
    for train, val, test in signer_rotations(sg):
        tr, te = np.isin(sg, train + [val]), sg == test
        md = CalibratedRocket(seed).fit(Xw[tr & dyn], y[tr & dyn], sg[tr & dyn])
        Pd = np.zeros((te.sum(), len(classes)))
        Pd[:, np.searchsorted(classes, md.classes_)] = md.predict_proba(Xw[te])
        mr = CalibratedRocket(seed).fit(Xw[tr], np.where(dyn[tr], "dynamic", "static"), sg[tr])
        r = mr.predict_proba(Xw[te])[:, list(mr.classes_).index("dynamic")]
        router_p[te] = r
        for name, fit in static_systems.items():
            ms = fit(tr)
            keep = np.isin(ms.classes_, classes)
            q = ms.predict_proba(HF[te])[:, keep]
            q = q / np.maximum(q.sum(1, keepdims=True), 1e-12)
            Ps = np.zeros((te.sum(), len(classes)))
            Ps[:, np.searchsorted(classes, ms.classes_[keep])] = q
            out[f"{name} | static model only"][te] = Ps
            out[f"{name} | combined, perfect router"][te] = np.where(dyn[te][:, None], Pd, Ps)
            out[f"{name} | combined, learned router (hard)"][te] = np.where((r > 0.5)[:, None], Pd, Ps)
            out[f"{name} | combined, learned router (soft)"][te] = r[:, None] * Pd + (1 - r)[:, None] * Ps
        print(f"fold {test} done", flush=True)
    return classes, out, router_p

if __name__ == "__main__":
    build_static_windows()

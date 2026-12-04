"""
Round 2 (4 Dec 2026): fewer extra letters (step 1) and more training frames
(step 2), on the 47 videos of the 10 fully static words. Same test rules as
run.py / step2.py: every video of the test word is out of training; no word list.

Training (features: 74 + up/down)
  T, T+S, T+K+S          as before (S = cleaned video holds, K = Kamran's images)
  takes: 1 frame         the median frame of each webcam take (as before)
  takes: 10 frames       10 frames from the settled middle of each take (step 2)

Read-outs, all on the holds Algorithm 2 finds, a letter per hold by majority
over the hold's 11 frames:
  majority               as step2.py
  + merge repeats        two neighbouring holds with the same letter become one
  + drop unsure          ... and a hold is dropped when fewer than a share q of
                         its frames agree with its letter
  frame runs             no holds: a letter is written when the per-frame
                         prediction stays the same for K frames in a row (the
                         ICIT paper's Algorithm-1), repeats merged
q and K are chosen by leave-one-word-out over the 10 words: for each test word,
the value that scores best on the other 9 words' videos is applied to it.

    python results/2026-12-03_word_cer/take_frames.py 10
    python results/2026-12-03_word_cer/extract_windows.py <video_root>
    python results/2026-12-03_word_cer/extract_all_frames.py <video_root>
    PSL_KAMRAN_DIR=~/Desktop/train python results/2026-12-03_word_cer/round2.py
"""
import os, sys
from collections import Counter
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import *  # noqa: F401,F403

UD = True
W = np.load("scratch/hold_windows.npz")
WP, WH = W["P"], W["hold"]
A = np.load("scratch/all_frames.npz")
TF = np.load("scratch/take_frames.npz")
st = ~np.isin(TF["letter"], DYNAMIC_LETTERS)
TFP, TFy = TF["P"][st], TF["letter"][st]
static_clips = [(s, v) for s, v in clips if not set(lex[spell[(s, v)]]) & DYN]
aclip = {(s, v): i for i, (s, v) in enumerate(zip(A["signer"], A["video"]))}
Q_GRID = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7]
K_GRID = [3, 5, 7, 10, 12, 15, 20]


def train(cfg, word, frames):
    P, y = train_rows(cfg, word)
    if frames > 1:                       # swap the one-frame takes for the multi-frame ones
        user_n = int((user & static).sum())
        P = np.concatenate([TFP, P[user_n:]]); y = np.concatenate([TFy, y[user_n:]])
    return ev.svm().fit(feats(P, UD), y)


def merge(seq):
    return [l for i, l in enumerate(seq) if i == 0 or l != seq[i - 1]]


def runs(letters, frames, K):
    out, cur, n, last = [], None, 0, None
    for l, f in zip(letters, frames):
        if l == cur and last is not None and f == last + 1:
            n += 1
        else:
            cur, n = l, 1
        last = f
        if n == K:
            out.append(l)
    return merge(out)


rec = []                                 # per clip: everything needed to score any setting
for cfg in ("T", "T+S", "T+K+S"):
    for frames in (1, 10):
        cache = {}
        for s, v in static_clips:
            word = spell[(s, v)]
            key = word if "S" in cfg else ""
            if key not in cache:
                cache[key] = train(cfg, word, frames)
            m = cache[key]
            classes = np.array(m.classes_)
            idx = np.where((MF.signer == s).to_numpy() & (MF.video == v).to_numpy() & fok)[0]
            holds = []
            for i in idx:
                fr = WP[WH == i]
                lab = m.predict(feats(fr if len(fr) else PF[[i]], UD))
                c = Counter(lab).most_common(1)[0]
                holds.append((c[0], c[1] / len(lab)))
            a = aclip[(s, v)]
            sel = A["clip"] == a
            per_frame = m.predict(feats(A["P"][sel], UD))
            rec.append({"model": cfg, "takes": f"{frames} frame" + ("s" if frames > 1 else ""),
                        "signer": s, "video": v, "word": word, "truth": lex[word],
                        "holds": holds, "pf": per_frame, "pf_frames": A["frame"][sel]})
        print(cfg, frames, "done", file=sys.stderr)


def output(r, how, q=0.0, K=10):
    if how == "frame runs":
        return runs(list(r["pf"]), list(r["pf_frames"]), K)
    seq = [l for l, agree in r["holds"] if how != "+ drop unsure" or agree >= q]
    return seq if how == "majority" else merge(seq)


def score(rs, outs):
    ed = sum(edits(o, r["truth"]) for r, o in zip(rs, outs))
    n = sum(len(r["truth"]) for r in rs)
    nm = sum(max(len(r["truth"]), len(o)) for r, o in zip(rs, outs))
    return 100 * (1 - ed / n), 100 * (1 - ed / nm)


rows, chosen, per_clip = [], [], []
R = pd.DataFrame(rec)
for (cfg, takes), g in R.groupby(["model", "takes"], sort=False):
    g = g.to_dict("records")
    for how, grid, par in (("majority", [None], None), ("+ merge repeats", [None], None),
                           ("+ drop unsure", Q_GRID, "q"), ("frame runs", K_GRID, "K")):
        outs = [None] * len(g)
        for w in sorted({r["word"] for r in g}):
            test = [i for i, r in enumerate(g) if r["word"] == w]
            tune = [i for i, r in enumerate(g) if r["word"] != w]
            best = None
            if par:
                best = max(grid, key=lambda val: score([g[i] for i in tune],
                           [output(g[i], how, **{par: val}) for i in tune])[0])
                chosen.append({"model": cfg, "takes": takes, "readout": how, "test word": w, par: best})
            for i in test:
                outs[i] = output(g[i], how, **({par: best} if par else {}))
        for view, keep in (("all", lambda r: True),
                           ("front", lambda r: not r["signer"].startswith(("signer4", "signer5"))),
                           ("tilted", lambda r: r["signer"].startswith(("signer4", "signer5")))):
            ii = [i for i, r in enumerate(g) if keep(r)]
            a, b = score([g[i] for i in ii], [outs[i] for i in ii])
            rows.append({"model": cfg, "takes": takes, "readout": how, "view": view,
                         "clips": len(ii), "1-CER % (N=true)": round(a, 1), "1-CER % (N=max)": round(b, 1),
                         "spelled exactly %": round(100 * np.mean([outs[i] == g[i]["truth"] for i in ii]), 1),
                         "letters out / true": round(sum(len(outs[i]) for i in ii) /
                                                     sum(len(g[i]["truth"]) for i in ii), 2)})
        for i, r in enumerate(g):
            per_clip.append({"model": cfg, "takes": takes, "readout": how, "signer": r["signer"],
                             "word": r["word"], "truth": " ".join(r["truth"]), "output": " ".join(outs[i])})

out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "round2_summary.csv"), index=False)
pd.DataFrame(chosen).to_csv(os.path.join(OUT, "round2_chosen_settings.csv"), index=False)
pd.DataFrame(per_clip).to_csv(os.path.join(OUT, "round2_per_clip.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(out[out.view == "all"].to_string(index=False))

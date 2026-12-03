"""
Step 2: judge each letter from every frame of its hold, not one frame
(3 Dec 2026). The 47 clips of the 10 fully static words; holds found by
Algorithm 2; same models and splits as run.py (the test word is never in
training).

Per hold, three read-outs from the same model:
  one frame   the frame used so far (the motion minimum, or nearest detected)
  average     class scores averaged over every detected frame of the 11-frame
              window (what the live page does)
  majority    the most common per-frame letter in the window (the ICIT paper's
              Sign Translation Algorithm-2)
Each gives a letter per hold (no word list) and a decoded word (54-word list,
browser settings). Scored as run.py. Nothing is tuned on these clips.

    python results/2026-12-03_word_cer/extract_windows.py <video_root>   # once
    PSL_KAMRAN_DIR=~/Desktop/train python results/2026-12-03_word_cer/step2.py
"""
import os, sys
from collections import Counter
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import *  # noqa: F401,F403  data, cleaning, train_rows, feats, edits

W = np.load("scratch/hold_windows.npz")
WP, WH = W["P"], W["hold"]
static_clips = [(s, v) for s, v in clips if not set(lex[spell[(s, v)]]) & DYN]

rows = []
for cfg in ("T", "T+K", "T+S", "T+K+S"):
    for ud in (False, True):
        cache = {}
        for s, v in static_clips:
            word = spell[(s, v)]
            key = word if "S" in cfg else ""
            if key not in cache:
                P, y = train_rows(cfg, word)
                cache[key] = ev.svm().fit(feats(P, ud), y)
            m = cache[key]
            classes = list(m.classes_)
            truth = lex[word]
            idx = np.where((MF.signer == s).to_numpy() & (MF.video == v).to_numpy() & fok)[0]
            one = wd.vote_share(m, feats(PF[idx], ud))
            avg, maj = [], []
            for k, i in enumerate(idx):
                fr = WP[WH == i]
                if len(fr) == 0:
                    avg.append(one[k]); maj.append(classes[one[k].argmax()]); continue
                S = wd.vote_share(m, feats(fr, ud))
                avg.append(S.mean(0))
                maj.append(Counter(classes[j] for j in S.argmax(1)).most_common(1)[0][0])
            avg = np.array(avg)
            for how, S, raw in (("one frame", one, [classes[j] for j in one.argmax(1)]),
                                ("average", avg, [classes[j] for j in avg.argmax(1)]),
                                ("majority", None, maj)):
                if S is None:                    # majority: one-hot scores for the decoder
                    S = np.array([[float(c == l) for c in classes] for l in raw])
                ranked = wd.decode_aligned(S, classes, lex, None, ins=0.0, dele=-0.5,
                                           wild_letters=DYNAMIC_LETTERS)
                dec = lex.get(ranked[0], [])
                rows.append({"model": cfg, "updown": ud, "readout": how, "signer": s, "video": v,
                             "word": word, "n": len(truth), "raw_len": len(raw), "dec_len": len(dec),
                             "raw_ed": edits(raw, truth), "dec_ed": edits(dec, truth),
                             "word_right": int(ranked[0] == word), "raw": " ".join(raw)})
        print(cfg, ud, "done", file=sys.stderr)

t = pd.DataFrame(rows)
t["view"] = np.where(t.signer.str[:7].isin(["signer4", "signer5"]), "tilted", "front")
t.to_csv(os.path.join(OUT, "step2_per_clip.csv"), index=False)
out = []
for (cfg, ud, how), g in t.groupby(["model", "updown", "readout"], sort=False):
    for view, x in (("all", g), ("front", g[g.view == "front"]), ("tilted", g[g.view == "tilted"])):
        r = {"model": cfg, "features": "74+updown" if ud else "74", "readout": how, "view": view,
             "clips": len(x)}
        for col, ed, ln in (("raw", "raw_ed", "raw_len"), ("decoded", "dec_ed", "dec_len")):
            r[f"{col} 1-CER % (N=true)"] = round(100 * (1 - x[ed].sum() / x.n.sum()), 1)
            r[f"{col} 1-CER % (N=max)"] = round(100 * (1 - x[ed].sum() / np.maximum(x.n, x[ln]).sum()), 1)
        r["word right %"] = round(100 * x.word_right.mean(), 1)
        out.append(r)
out = pd.DataFrame(out)
out.to_csv(os.path.join(OUT, "step2_summary.csv"), index=False)
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(out[out.view == "all"].to_string(index=False))

"""
Word-level 1 - CER on the PSL-CFRT videos of the 10 fully static words, the
professor's metric, with our static-letter SVM (3 Dec 2026).

Holds: found unaided by SOFI Algorithm 2 (freeseg_landmarks.npy, cached).
Letter model: the shipped SVM recipe on the 30 static letters, trained on
  public   our webcam takes only (none of the five PSL-CFRT signers)
  local    our webcam takes + Kamran's images (Kamran's images are key frames
           of these same videos: same signers, possibly the same frames, so
           this is NOT a new-person test)
Two read-outs per clip, both scored as CER = edit distance / true letters:
  raw      the best letter for each hold, no word list (like a frame detector)
  decoded  the top word from the 54-word list, browser settings fixed in
           advance (vote share, ins 0, dele -0.5, no prior, dynamic letters as slots)
No settings are tuned on these clips.

    PSL_KAMRAN_DIR=~/Desktop/train python results/2026-12-03_static_words_cer/run.py
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, ".")
import end_to_end as e2e, evaluation as ev, word_decode as wd
import export_geometry_model as egm
from splits import DYNAMIC_LETTERS

OUT = os.path.dirname(os.path.abspath(__file__))
DYN = set(DYNAMIC_LETTERS)


def edits(a, b):
    D = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        prev, D[0] = D[0], i
        for j, z in enumerate(b, 1):
            prev, D[j] = D[j], min(D[j] + 1, D[j - 1] + 1, prev + (x != z))
    return int(D[-1])


d = e2e._data()
lex = d["lex"]
static_words = {w for w, l in lex.items() if not set(l) & DYN}
clips = sorted({(s, v) for s, v in zip(d["sg"], d["vd"]) if d["spell"][(s, v)] in static_words})
print(f"{len(clips)} clips of {len(static_words)} fully static words", file=sys.stderr)

rows = []
for name, kam in (("public: our takes only", False), ("local: our takes + Kamran", True)):
    F, y, g = egm.training_data(with_kamran=kam, with_video=False)
    model = ev.svm().fit(F, y)
    classes = list(model.classes_)
    print(f"{name}: {len(y)} rows, people {sorted(set(g))}", file=sys.stderr)
    for s, v in clips:
        word = d["spell"][(s, v)]
        truth = lex[word]
        fr = np.where((d["fsg"] == s) & (d["fvd"] == v) & d["fok"])[0]
        S = wd.vote_share(model, d["Ff"][fr]) if len(fr) else np.zeros((0, len(classes)))
        raw = [classes[i] for i in S.argmax(1)] if len(S) else []
        ranked = wd.decode_aligned(S, classes, lex, None, ins=0.0, dele=-0.5,
                                   wild_letters=DYNAMIC_LETTERS) if len(S) else []
        top = ranked[0] if ranked else ""
        rows.append({"model": name, "signer": s, "video": v, "word": word, "n_letters": len(truth),
                     "n_holds": len(raw), "raw": " ".join(raw),
                     "raw_edits": edits(raw, truth), "decoded": top,
                     "decoded_edits": edits(lex.get(top, []), truth), "word_right": int(top == word)})

t = pd.DataFrame(rows)
t.to_csv(os.path.join(OUT, "per_clip.csv"), index=False)
summ = []
for name, g in t.groupby("model", sort=False):
    N = g.n_letters.sum()
    for lab, sub in [("all signers", g)] + [(s, x) for s, x in g.groupby("signer")]:
        n = sub.n_letters.sum()
        summ.append({"model": name, "test": lab, "clips": len(sub),
                     "raw 1-CER %": round(100 * (1 - sub.raw_edits.sum() / n), 1),
                     "decoded 1-CER %": round(100 * (1 - sub.decoded_edits.sum() / n), 1),
                     "word right %": round(100 * sub.word_right.mean(), 1)})
summ = pd.DataFrame(summ)
summ.to_csv(os.path.join(OUT, "summary.csv"), index=False)
print(summ.to_string(index=False))

"""
Time-series classifiers for the 11 dynamic letters (`dynamic_letters.ipynb`).

Every model takes sequences X of shape (n, T, C) from
`dynamic_sequences.sequence_features` and exposes fit / predict_proba /
predict / classes_. The static models (models.py, letter_models.py,
torch_models.py) are not touched.

Neural sequence models (PyTorch)
    "RNN"          vanilla Elman RNN (tanh)
    "LSTM"         one-layer LSTM
    "GRU"          one-layer GRU
    "BiLSTM"       bidirectional LSTM
    "TCN"          1D temporal convolution, dilations 1-2-4
    "Transformer"  2-layer encoder with learned positions
All: hidden 64, dropout 0.3, AdamW (lr 2e-3, wd 1e-2), label smoothing 0.1,
class-weighted loss (the classes run from 4 to 114 examples), and two
augmentations applied per batch: Gaussian noise on the standardised channels
and a random time crop-and-stretch. Settings were fixed before any test
signer was scored.

Number of epochs: when a validation set is passed to `fit`, the model is
trained on the training set while the validation loss is tracked, the epoch
with the lowest (5-epoch smoothed) validation loss is chosen, and the model is
then retrained on training + validation for that many epochs. So the
validation signer chooses the epoch count and then also contributes data, the
same amount of data the scikit-learn models get.

Classical time-series models
    Rocket          random dilated convolution kernels + ridge (Dempster et al. 2020)
    DTW1NN          1-nearest-neighbour under dynamic time warping
    summary_stats   per-channel statistics over time, fed to any tabular model
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.linear_model import RidgeClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(max(1, torch.get_num_threads()))


# ─── shared helpers ──────────────────────────────────────────────────────────
class ChannelScaler:
    """Standardise each channel with statistics over all training frames."""

    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mu, self.sd = flat.mean(0), flat.std(0) + 1e-6
        return self

    def transform(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


def _class_weights(yi, k):
    cnt = np.bincount(yi, minlength=k).astype(float)
    w = np.where(cnt > 0, len(yi) / (k * np.maximum(cnt, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


def _augment(x, noise, rng):
    """Gaussian noise + random crop-and-stretch in time. x: (b, T, C) tensor."""
    b, T, _ = x.shape
    a = torch.tensor(rng.uniform(0, 0.15 * (T - 1), b), dtype=torch.float32)
    e = torch.tensor(rng.uniform(0.85 * (T - 1), T - 1, b), dtype=torch.float32)
    grid = a[:, None] + (e - a)[:, None] * torch.linspace(0, 1, T)[None]      # (b, T) source positions
    lo = grid.floor().long().clamp(0, T - 1)
    hi = (lo + 1).clamp(max=T - 1)
    w = (grid - lo.float())[..., None]
    idx = torch.arange(b)[:, None]
    x = x[idx, lo] * (1 - w) + x[idx, hi] * w
    return x + noise * torch.randn_like(x)


# ─── networks ────────────────────────────────────────────────────────────────
class RecurrentNet(nn.Module):
    def __init__(self, c, k, cell="lstm", hidden=64, bidirectional=False, dropout=0.3):
        super().__init__()
        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.inp = nn.Sequential(nn.Linear(c, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.rnn = rnn(hidden, hidden, batch_first=True, bidirectional=bidirectional)
        d = hidden * (2 if bidirectional else 1)
        # mean over time and the last state: the movement's overall shape and where it ends
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, k))

    def forward(self, x):
        h, _ = self.rnn(self.inp(x))
        return self.head(torch.cat([h.mean(1), h[:, -1]], 1))


class TCNNet(nn.Module):
    def __init__(self, c, k, hidden=64, dropout=0.3):
        super().__init__()
        layers, d_in = [], c
        for d in (1, 2, 4):
            layers += [nn.Conv1d(d_in, hidden, 3, padding=d, dilation=d), nn.BatchNorm1d(hidden),
                       nn.ReLU(), nn.Dropout(dropout)]
            d_in = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * hidden, k)

    def forward(self, x):
        h = self.body(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(2), h.amax(2)], 1))


class TransformerNet(nn.Module):
    def __init__(self, c, k, T, hidden=64, heads=4, layers=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Linear(c, hidden)
        self.pos = nn.Parameter(0.02 * torch.randn(1, T, hidden))
        enc = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, k))

    def forward(self, x):
        return self.head(self.enc(self.inp(x) + self.pos[:, :x.shape[1]]).mean(1))


ARCHS = {
    "RNN": lambda c, k, T: RecurrentNet(c, k, "rnn"),
    "LSTM": lambda c, k, T: RecurrentNet(c, k, "lstm"),
    "GRU": lambda c, k, T: RecurrentNet(c, k, "gru"),
    "BiLSTM": lambda c, k, T: RecurrentNet(c, k, "lstm", bidirectional=True),
    "TCN": lambda c, k, T: TCNNet(c, k),
    "Transformer": lambda c, k, T: TransformerNet(c, k, T),
}


class TorchSeq:
    """A sequence network with early stopping chosen on a validation set."""

    def __init__(self, arch="LSTM", seed=0, max_epochs=150, epochs=None, lr=2e-3, wd=1e-2,
                 smooth=0.1, noise=0.15, batch=32):
        self.arch, self.seed, self.max_epochs, self.epochs = arch, seed, max_epochs, epochs
        self.lr, self.wd, self.smooth, self.noise, self.batch = lr, wd, smooth, noise, batch

    def _run(self, X, yi, epochs, Xv=None, yv=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        k = len(self.classes_)
        net = ARCHS[self.arch](X.shape[2], k, X.shape[1])
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        wts = _class_weights(yi, k)
        Xt, yt = torch.tensor(X), torch.tensor(yi)
        val_losses = []
        for _ in range(epochs):
            net.train()
            order = rng.permutation(len(X))
            for s in range(0, len(X), self.batch):
                b = order[s:s + self.batch]
                if len(b) < 2:
                    continue
                out = net(_augment(Xt[b], self.noise, rng))
                loss = Fn.cross_entropy(out, yt[b], weight=wts, label_smoothing=self.smooth)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if Xv is not None:
                net.eval()
                with torch.no_grad():
                    lv = Fn.cross_entropy(net(torch.tensor(Xv)), torch.tensor(yv), weight=wts)
                val_losses.append(float(lv))
        return net, np.array(val_losses)

    def fit(self, X, y, X_val=None, y_val=None):
        self.classes_ = np.array(sorted(set(y) | (set(y_val) if y_val is not None else set())))
        idx = {c: i for i, c in enumerate(self.classes_)}
        self.scaler = ChannelScaler().fit(X if X_val is None else np.concatenate([X, X_val]))
        Xs, yi = self.scaler.transform(X), np.array([idx[c] for c in y])
        if X_val is None:
            self.net, _ = self._run(Xs, yi, self.epochs or self.max_epochs)
            return self
        Xvs, yvi = self.scaler.transform(X_val), np.array([idx[c] for c in y_val])
        _, vl = self._run(Xs, yi, self.max_epochs, Xvs, yvi)
        smooth = np.convolve(vl, np.ones(5) / 5, mode="valid")
        self.best_epoch_ = int(smooth.argmin()) + 5
        self.val_curve_ = vl
        self.net, _ = self._run(np.concatenate([Xs, Xvs]), np.concatenate([yi, yvi]), self.best_epoch_)
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.net(torch.tensor(self.scaler.transform(X))), 1).numpy()

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


# ─── ROCKET ──────────────────────────────────────────────────────────────────
class Rocket:
    """Random convolutional kernels (ROCKET, multivariate) + ridge classifier.

    Each kernel: length 7/9/11, Normal weights (mean removed), Uniform(-1, 1)
    bias, exponentially sampled dilation, random padding, a random subset of
    channels. Two features per kernel: proportion of positive values and max.
    """

    def __init__(self, n_kernels=2000, seed=0):
        self.n_kernels, self.seed = n_kernels, seed

    def _make_kernels(self, C, T):
        rng = np.random.default_rng(self.seed)
        ks = []
        for _ in range(self.n_kernels):
            L = int(rng.choice([7, 9, 11]))
            n_ch = int(2 ** rng.uniform(0, np.log2(min(C, L) + 1)))
            ch = rng.choice(C, n_ch, replace=False)
            w = np.zeros((C, L), np.float32)
            w[ch] = rng.normal(0, 1, (n_ch, L))
            w[ch] -= w[ch].mean()
            dmax = max(np.log2((T - 1) / (L - 1)), 0)
            d = int(2 ** rng.uniform(0, dmax))
            pad = ((L - 1) * d) // 2 if rng.integers(2) else 0
            ks.append((L, d, pad, w, float(rng.uniform(-1, 1))))
        groups = {}
        for L, d, pad, w, b in ks:
            groups.setdefault((L, d, pad), []).append((w, b))
        self.groups_ = [(L, d, pad, torch.tensor(np.stack([w for w, _ in g])),
                         torch.tensor([b for _, b in g], dtype=torch.float32))
                        for (L, d, pad), g in groups.items()]

    def transform(self, X):
        x = torch.tensor(self.scaler.transform(X)).transpose(1, 2)
        out = []
        with torch.no_grad():
            for L, d, pad, W, b in self.groups_:
                z = Fn.conv1d(x, W, b, padding=pad, dilation=d)
                out += [(z > 0).float().mean(2), z.amax(2)]
        return torch.cat(out, 1).numpy()

    def fit(self, X, y, X_val=None, y_val=None):
        if X_val is not None:
            X, y = np.concatenate([X, X_val]), np.concatenate([y, y_val])
        self.scaler = ChannelScaler().fit(X)
        self._make_kernels(X.shape[2], X.shape[1])
        self.model = make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(-1, 4, 12),
                                                                      class_weight="balanced"))
        self.model.fit(self.transform(X), y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        s = self.model.decision_function(self.transform(X))
        e = np.exp(s - s.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, X):
        return self.model.predict(self.transform(X))


# ─── DTW 1-NN ────────────────────────────────────────────────────────────────
def dtw_matrix(A, B, band=None):
    """DTW distance between every sequence in A (na, T, C) and B (nb, T, C)."""
    T = A.shape[1]
    band = T if band is None else band
    cost = ((A[:, None, :, None, :] - B[None, :, None, :, :]) ** 2).sum(-1) ** 0.5   # (na, nb, T, T)
    D = np.full((A.shape[0], B.shape[0], T + 1, T + 1), np.inf, np.float32)
    D[:, :, 0, 0] = 0
    for i in range(1, T + 1):
        for j in range(max(1, i - band), min(T, i + band) + 1):
            D[:, :, i, j] = cost[:, :, i - 1, j - 1] + np.minimum(
                np.minimum(D[:, :, i - 1, j], D[:, :, i, j - 1]), D[:, :, i - 1, j - 1])
    return D[:, :, T, T]


class DTW1NN:
    """1-nearest neighbour under DTW (Sakoe-Chiba band of 25 %), on standardised channels."""

    def __init__(self, band_frac=0.25):
        self.band_frac = band_frac

    def fit(self, X, y, X_val=None, y_val=None):
        if X_val is not None:
            X, y = np.concatenate([X, X_val]), np.concatenate([y, y_val])
        self.scaler = ChannelScaler().fit(X)
        self.X_, self.y_ = self.scaler.transform(X), np.asarray(y)
        self.classes_ = np.array(sorted(set(y)))
        return self

    def predict_proba(self, X):
        Xs = self.scaler.transform(X)
        band = max(1, int(self.band_frac * X.shape[1]))
        D = np.concatenate([dtw_matrix(Xs[s:s + 16], self.X_, band) for s in range(0, len(Xs), 16)])
        out = np.zeros((len(X), len(self.classes_)))
        out[np.arange(len(X)), np.searchsorted(self.classes_, self.y_[D.argmin(1)])] = 1
        return out

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


# ─── summary statistics over time ───────────────────────────────────────────
def summary_stats(X):
    """(n, 8C): mean, sd, min, max, last - first, and the means of the three thirds."""
    T = X.shape[1]
    th = np.array_split(np.arange(T), 3)
    return np.hstack([X.mean(1), X.std(1), X.min(1), X.max(1), X[:, -1] - X[:, 0]]
                     + [X[:, t].mean(1) for t in th])


class OnSummary:
    """Any scikit-learn classifier on `summary_stats` features."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y, X_val=None, y_val=None):
        if X_val is not None:
            X, y = np.concatenate([X, X_val]), np.concatenate([y, y_val])
        self.model.fit(summary_stats(X), y)
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(summary_stats(X))

    def predict(self, X):
        return self.model.predict(summary_stats(X))


class FrameVote:
    """Paper-style: a per-frame classifier, then the MODE of its frame predictions.

    [SEG] post-processes per-frame YOLO detections by the statistical mode
    within a segment. Here every frame of a training sequence is a row
    labelled with the letter; at test time each frame is classified and the
    most frequent letter wins (ties: higher mean probability).
    """

    def __init__(self, model, channels=None):
        self.model, self.channels = model, channels

    def _rows(self, X):
        Xc = X if self.channels is None else X[:, :, self.channels]
        return Xc.reshape(-1, Xc.shape[-1])

    def fit(self, X, y, X_val=None, y_val=None):
        if X_val is not None:
            X, y = np.concatenate([X, X_val]), np.concatenate([y, y_val])
        self.model.fit(self._rows(X), np.repeat(y, X.shape[1]))
        self.classes_ = self.model.classes_
        return self

    def predict_proba(self, X):
        p = self.model.predict_proba(self._rows(X)).reshape(len(X), X.shape[1], -1)
        votes = np.zeros((len(X), p.shape[2]))
        np.add.at(votes, (np.repeat(np.arange(len(X)), X.shape[1]), p.argmax(2).ravel()), 1)
        return votes + 1e-3 * p.mean(1)          # mean probability only breaks ties

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


# ─── evaluation loop ─────────────────────────────────────────────────────────
def loso(make, X, y, signers, seeds=(0,), use_val=True):
    """Rotated leave-one-signer-out, exactly the `splits.signer_rotations` design.

    For each rotation: train on three signers, validation signer passed to
    `fit` (the neural models choose their epoch count on it, every model then
    trains on it too), test signer scored once. Returns a dict:
        classes  sorted labels
        proba    (n_seeds, n, k) held-out class scores, rows in input order
        epochs   chosen epoch counts (neural models only)
    """
    from splits import signer_rotations
    classes = np.array(sorted(set(y)))
    out = np.zeros((len(seeds), len(y), len(classes)))
    epochs = []
    for r, (train, val, test) in enumerate(signer_rotations(signers)):
        tr, va, te = np.isin(signers, train), signers == val, signers == test
        for si, seed in enumerate(seeds):
            m = make(seed)
            if use_val:
                m.fit(X[tr], y[tr], X[va], y[va])
            else:
                m.fit(X[tr | va], y[tr | va])
            p = m.predict_proba(X[te])
            cols = np.searchsorted(classes, m.classes_)
            out[si][np.ix_(np.where(te)[0], cols)] = p
            if hasattr(m, "best_epoch_"):
                epochs.append(m.best_epoch_)
    return {"classes": classes, "proba": out, "epochs": epochs}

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

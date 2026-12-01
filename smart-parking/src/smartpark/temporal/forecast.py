"""Forecast lot occupancy 15/30/60 minutes ahead from the last 2 hours.

Data: the per-lot occupancy-rate series derived from PKLot's 5-minute frames
(from ground-truth labels, or from the vision model's own predictions in the
app). Gaps longer than ``max_gap_min`` (nights, missing captures) split the
series into segments; windows never cross a segment boundary and short gaps
are linearly interpolated on the 5-minute grid. Splits follow the day-level
split of the images, so no test day is seen in training.

Models: deep vanilla RNN (tanh), stacked LSTM, Transformer encoder — against
persistence and ridge-regression baselines.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from smartpark.data.pklot import LOTS, WEATHERS
from smartpark.eval.metrics import regression_report
from smartpark.utils import Timer, experiment_dir, get_device, get_logger, save_json, set_seed, use_agg_backend

log = get_logger(__name__)


# ------------------------------------------------------------------- data
def segments(ts: pd.DataFrame, freq_min: int, max_gap_min: int) -> list[pd.DataFrame]:
    """Split each lot's series at large gaps and resample onto a regular grid."""
    out = []
    for lot, g in ts.groupby("lot"):
        g = g.sort_values("timestamp").drop_duplicates("timestamp")
        gap = g.timestamp.diff().dt.total_seconds().div(60).fillna(0)
        seg_id = (gap > max_gap_min).cumsum()
        for _, s in g.groupby(seg_id):
            if len(s) < 3:
                continue
            s = s.set_index("timestamp")
            grid = pd.date_range(s.index[0].round(f"{freq_min}min"), s.index[-1].round(f"{freq_min}min"), freq=f"{freq_min}min")
            num = s[["occupancy_rate"]].reindex(s.index.union(grid)).interpolate("time").reindex(grid)
            cat = s[["weather", "split", "lot", "date"]].reindex(s.index.union(grid)).ffill().bfill().reindex(grid)
            seg = pd.concat([num, cat], axis=1).reset_index(names="timestamp")
            out.append(seg)
    return out


def featurize(seg: pd.DataFrame) -> np.ndarray:
    t = seg.timestamp
    hod = (t.dt.hour + t.dt.minute / 60) / 24 * 2 * np.pi
    dow = t.dt.dayofweek / 7 * 2 * np.pi
    f = [seg.occupancy_rate.values, np.sin(hod), np.cos(hod), np.sin(dow), np.cos(dow)]
    f += [(seg.weather == w).astype(float).values for w in WEATHERS]
    f += [(seg.lot == l).astype(float).values for l in LOTS]
    return np.stack(f, 1).astype(np.float32)


def make_windows(segs, window: int, horizons: list[int]):
    data = {s: {"X": [], "Y": [], "meta": []} for s in ("train", "val", "test")}
    H = max(horizons)
    for seg in segs:
        F_ = featurize(seg)
        y = seg.occupancy_rate.values.astype(np.float32)
        for t in range(window, len(seg) - H + 1):
            split = seg.split.iloc[t - 1]
            data[split]["X"].append(F_[t - window:t])
            data[split]["Y"].append([y[t - 1 + h] for h in horizons])
            data[split]["meta"].append((seg.lot.iloc[t - 1], str(seg.timestamp.iloc[t - 1])))
    for s in data:
        data[s]["X"] = np.array(data[s]["X"], np.float32).reshape(-1, window, 5 + len(WEATHERS) + len(LOTS))
        data[s]["Y"] = np.array(data[s]["Y"], np.float32).reshape(-1, len(horizons))
    return data


# ----------------------------------------------------------------- models
class RNNForecaster(nn.Module):
    """Deep (stacked) recurrent forecaster: cell in {rnn (tanh), lstm, gru}."""

    def __init__(self, n_in, n_out, hidden=64, layers=2, cell="lstm", dropout=0.1):
        super().__init__()
        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        kw = {"nonlinearity": "tanh"} if cell == "rnn" else {}
        self.rnn = rnn(n_in, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0, **kw)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_out))
        self.cell = cell

    def forward(self, x):
        h, _ = self.rnn(x)
        # predict the change from the last observed rate (residual): easier and better calibrated
        return x[:, -1:, 0] + self.head(h[:, -1])


class AttnBlock(nn.Module):
    def __init__(self, d, heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d))
        self.weights = None

    def forward(self, x, mask=None):
        a, w = self.attn(self.n1(x), self.n1(x), self.n1(x), attn_mask=mask, need_weights=True)
        self.weights = w.detach()
        x = x + a
        return x + self.ff(self.n2(x))


class TransformerForecaster(nn.Module):
    def __init__(self, n_in, n_out, d=64, layers=2, heads=4, max_len=512):
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len)[:, None]
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.blocks = nn.ModuleList([AttnBlock(d, heads) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_out))

    def forward(self, x):
        T = x.shape[1]
        h = self.inp(x) + self.pe[:T]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        for b in self.blocks:
            h = b(h, causal)
        return x[:, -1:, 0] + self.head(h[:, -1])

    def attention_maps(self):
        return [b.weights for b in self.blocks]


def build_forecaster(arch, n_in, n_out, fc):
    if arch in ("rnn", "lstm", "gru"):
        return RNNForecaster(n_in, n_out, fc["hidden"], fc["layers"], arch)
    if arch == "transformer":
        return TransformerForecaster(n_in, n_out, fc["hidden"], fc["layers"], heads=4 if fc["hidden"] % 4 == 0 else 1)
    raise ValueError(arch)


# ---------------------------------------------------------------- training
def fit(model, data, fc, device):
    Xtr, Ytr = torch.tensor(data["train"]["X"]), torch.tensor(data["train"]["Y"])
    Xva, Yva = torch.tensor(data["val"]["X"]).to(device), torch.tensor(data["val"]["Y"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=fc["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    best, state, hist = float("inf"), None, {"train": [], "val": []}
    model.to(device)
    for ep in range(fc["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr))
        tot = 0.0
        for s in range(0, len(Xtr), fc["batch_size"]):
            b = perm[s:s + fc["batch_size"]]
            loss = nn.functional.huber_loss(model(Xtr[b].to(device)), Ytr[b].to(device), delta=0.1)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vl = nn.functional.l1_loss(model(Xva), Yva).item() if len(Xva) else tot / len(Xtr)
        sched.step(vl)
        hist["train"].append(tot / len(Xtr)); hist["val"].append(vl)
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return hist


def evaluate(pred: np.ndarray, Y: np.ndarray, horizons, n_spaces: float | None = None) -> dict:
    r = {}
    for j, h in enumerate(horizons):
        rep = regression_report(Y[:, j], pred[:, j])
        r[f"+{h * 5}min"] = rep
    return r


def lstm_gate_stats(model: RNNForecaster, x: torch.Tensor) -> dict:
    """Unroll layer-0 LSTM manually to expose sigmoid gates vs tanh candidate."""
    W_ih, W_hh = model.rnn.weight_ih_l0, model.rnn.weight_hh_l0
    b = model.rnn.bias_ih_l0 + model.rnn.bias_hh_l0
    H = W_hh.shape[1]
    h = torch.zeros(x.shape[0], H); c = torch.zeros_like(h)
    gates = {"input(sigmoid)": [], "forget(sigmoid)": [], "candidate(tanh)": [], "output(sigmoid)": []}
    with torch.no_grad():
        for t in range(x.shape[1]):
            z = x[:, t] @ W_ih.T + h @ W_hh.T + b
            i, f, g, o = z.chunk(4, 1)
            i, f, g, o = i.sigmoid(), f.sigmoid(), g.tanh(), o.sigmoid()
            c = f * c + i * g
            h = o * c.tanh()
            for k, v in zip(gates, (i, f, g, o)):
                gates[k].append(v)
    return {k: torch.cat(v).flatten().numpy() for k, v in gates.items()}


def run(cfg) -> dict:
    use_agg_backend()
    import matplotlib.pyplot as plt

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    tc, fc = cfg["data"]["timeseries"], cfg["forecast"]
    out = experiment_dir(cfg, "forecast")
    ts = pd.read_csv(Path(cfg["paths"]["processed"]) / "timeseries.csv", parse_dates=["timestamp"])
    segs = segments(ts, tc["freq_min"], tc["max_gap_min"])
    data = make_windows(segs, tc["window"], tc["horizons"])
    hz = tc["horizons"]
    R = {"windows": {s: int(len(d["Y"])) for s, d in data.items()}, "horizons_min": [h * 5 for h in hz]}
    log.info("forecast windows: %s", R["windows"])
    Xte, Yte = data["test"]["X"], data["test"]["Y"]

    # baselines
    R["persistence"] = evaluate(np.repeat(Xte[:, -1:, 0], len(hz), 1), Yte, hz)
    from sklearn.linear_model import Ridge

    ridge = Ridge(alpha=1.0).fit(data["train"]["X"].reshape(len(data["train"]["X"]), -1), data["train"]["Y"])
    R["ridge"] = evaluate(ridge.predict(Xte.reshape(len(Xte), -1)), Yte, hz)

    preds = {}
    n_in = Xte.shape[-1]
    for arch in fc["archs"]:
        set_seed(cfg["seed"])
        model = build_forecaster(arch, n_in, len(hz), fc)
        with Timer() as t:
            hist = fit(model, data, fc, device)
        model.eval()
        with torch.no_grad():
            p = model(torch.tensor(Xte).to(device)).cpu().numpy()
        preds[arch] = p
        R[arch] = evaluate(p, Yte, hz)
        R[arch + "_meta"] = {"train_seconds": t.seconds, "n_parameters": int(sum(q.numel() for q in model.parameters())),
                             "loss_curve": hist}
        torch.save(model.state_dict(), out / f"{arch}.pt")
        log.info("%s MAE %s", arch, {k: round(v["MAE"], 4) for k, v in R[arch].items()})
        if arch == "lstm":
            g = lstm_gate_stats(model.cpu(), torch.tensor(Xte[:64]))
            fig, ax = plt.subplots(figsize=(7, 3.5))
            for k, v in g.items():
                ax.hist(v, bins=40, alpha=0.5, label=k, density=True)
            ax.set(title="LSTM gate activations: sigmoid gates in (0,1), tanh candidate in (-1,1)")
            ax.legend(fontsize=8)
            fig.savefig(out / "figures" / "lstm_gates.png", dpi=110); plt.close(fig)
            model.to(device)
        if arch == "transformer":
            with torch.no_grad():
                model(torch.tensor(Xte[:256]).to(device))
            A = model.attention_maps()[-1].mean(0).cpu().numpy()
            fig, ax = plt.subplots(figsize=(4.5, 4))
            im = ax.imshow(A, cmap="viridis"); plt.colorbar(im)
            ax.set(title="Mean causal self-attention (last layer)", xlabel="key step (5 min)", ylabel="query step")
            fig.savefig(out / "figures" / "transformer_attention.png", dpi=110); plt.close(fig)

    # forecast plot over one test lot-day (60-min horizon)
    meta = data["test"]["meta"]
    if meta:
        lot0 = meta[0][0]
        day0 = meta[0][1][:10]
        idx = [i for i, (l, t) in enumerate(meta) if l == lot0 and t.startswith(day0)]
        x_t = pd.to_datetime([meta[i][1] for i in idx])
        fig, ax = plt.subplots(figsize=(10, 3.8))
        j = len(hz) - 1
        ax.plot(x_t, Yte[idx, j], "k-", lw=2, label="actual (t+60 min)")
        for arch, p in preds.items():
            ax.plot(x_t, p[idx, j], label=arch)
        ax.plot(x_t, Xte[idx, -1, 0], ":", c="grey", label="persistence")
        ax.set(title=f"{lot0} {day0}: occupancy forecast 60 min ahead", ylabel="occupancy rate")
        ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.autofmt_xdate(); fig.savefig(out / "figures" / "forecast_test_day.png", dpi=110); plt.close(fig)
    save_json(R, out / "results.json")
    return R

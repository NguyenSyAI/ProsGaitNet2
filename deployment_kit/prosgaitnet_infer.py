"""ProsGaitNet stand-alone inference: resampling, personalization (AdaBN), 100-ms forecasting, event decoding.

Re-implements, without changing behaviour, the code used for the publication:
  * resampling .................. ProsGaitNet_01_Dataset_Preparation.ipynb, Cell 7, resample_recordings
  * model ....................... ProsGaitNet_S1_Run04_Source_Only.ipynb, Cell 7 (EventEncoderV31, DomainBatchNormV23)
  * input scaling ............... ForecastWindowsV31.__getitem__ ; scaler = source-training statistics (study_contract.json)
  * personalization ............. ProsGaitNet_S1_Run09_Own_User_AdaBN_10s_90s.ipynb, Cell 9, rq3_recalibrate_bn
  * calibration windows ......... ProsGaitNet_S1_Run08_Budget_*.ipynb, Cell 5, _publication_budget_calibration
  * event decoding .............. Run 3, Cell 11, _score_block_forecast_cutoffs

Usage (command line):
  python prosgaitnet_infer.py --model models/prosgaitnet_seed42_heldout-T02.pt \
         --calibrate walk1.csv [walk2.csv ...] --calibrate-seconds 90 \
         --input recording1.csv [recording2.csv ...] --output events.csv [--save-probabilities probs.npz]

CSV input: column Time (ms) plus the 16 FEATURE_COLUMNS below (acceleration in g, angular velocity in deg/s,
study axis orientation). Data from another sensor system must first be converted with calibrate_new_sensor.py.
Only numpy, pandas and torch are required. See instruction.pdf for the full specification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

FS = 100
STEP_MS = 1000 / FS
HISTORY = 100          # 1 s of input
HORIZON = 10           # 10 x 10 ms = 100 ms forecast
STRIDE = 10            # one forecast block every 100 ms
LONG_GAP_MS = 30.0
REFRACTORY_MS = 100.0
EVENTS = ["HS", "P1", "P2", "P3", "P4", "TO"]
FEATURE_COLUMNS = [f"{kind}{sensor}" for sensor in (5, 4) for kind in (
    "acc_x", "acc_y", "acc_z", "norm_acc", "gyro_x", "gyro_y", "gyro_z", "norm_gyro")]
# Source-training scaler (identical in every study_contract.json of the published runs).
SCALER_MEAN = np.array([-0.938599169254303, -0.11668054014444351, 0.2883511483669281, 1.09557044506073,
                        1.017315149307251, 9.511178016662598, -5.385830879211426, 141.31625366210938,
                        -0.8370492458343506, 0.18980517983436584, 0.8083832263946533, 1.2989627122879028,
                        6.129183292388916, 3.4015390872955322, 3.3621103763580322, 173.29335021972656], np.float32)
SCALER_STD = np.array([0.3163866102695465, 0.25649595260620117, 0.33930718898773193, 0.2418150007724762,
                       42.96681594848633, 143.0966339111328, 95.41889953613281, 107.60008239746094,
                       0.46567511558532715, 0.2855711877346039, 0.42458200454711914, 0.4260641932487488,
                       40.15021896362305, 212.86505126953125, 73.17276763916016, 149.35757446289062], np.float32)


# --------------------------------------------------------------------------- model (verbatim architecture)
class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, dilation=1, dropout=0.2):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(cin, cout, 3, padding=dilation, dilation=dilation), nn.BatchNorm1d(cout), nn.ReLU(),
            nn.Dropout(dropout), nn.Conv1d(cout, cout, 3, padding=dilation, dilation=dilation), nn.BatchNorm1d(cout))
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return torch.relu(self.layers(x) + self.skip(x))


class DomainBatchNorm(nn.Module):
    """Shared gamma/beta with separate source/target running statistics (DomainBatchNormV23)."""

    def __init__(self, original: nn.BatchNorm1d):
        super().__init__()
        self.eps, self.momentum, self.domain = original.eps, original.momentum, "target"
        self.weight = nn.Parameter(original.weight.detach().clone())
        self.bias = nn.Parameter(original.bias.detach().clone())
        for d in ("source", "target"):
            self.register_buffer(d + "_mean", original.running_mean.detach().clone())
            self.register_buffer(d + "_var", original.running_var.detach().clone())
            self.register_buffer(d + "_count", original.num_batches_tracked.detach().clone())

    def forward(self, x):
        count = getattr(self, self.domain + "_count")
        if self.training:
            count.add_(1)
        factor = (1.0 / float(count)) if self.momentum is None else self.momentum
        return F.batch_norm(x, getattr(self, self.domain + "_mean"), getattr(self, self.domain + "_var"),
                            self.weight, self.bias, self.training, factor, self.eps)


def _replace_bn(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm1d):
            setattr(module, name, DomainBatchNorm(child))
        else:
            _replace_bn(child)


class Encoder(nn.Module):
    """CNN + GRU + attention encoder and 100-ms event head (EventEncoderV31)."""

    def __init__(self, forecast_steps=HORIZON):
        super().__init__()
        self.forecast_steps = forecast_steps
        self.stem = nn.Sequential(nn.Conv1d(16, 24, 3, padding=1), nn.BatchNorm1d(24), nn.ReLU())
        self.multiscale = nn.ModuleList([nn.Conv1d(24, 16, k, padding=k // 2) for k in (3, 5, 7)])
        self.multiscale_norm = nn.BatchNorm1d(48)
        self.residual = nn.Sequential(ResidualBlock(48, 32, 1, .2), ResidualBlock(32, 32, 2, .2))
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.attention = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Dropout(.2), nn.Linear(64, 1))
        self.dropout = nn.Dropout(.2)
        self.event_head = nn.Linear(32, forecast_steps * 6)

    def forward(self, x):                       # x: [B, 100, 16] standardized
        x = self.stem(x.transpose(1, 2))
        x = torch.cat([b(x) for b in self.multiscale], dim=1)
        x = self.dropout(self.residual(torch.relu(self.multiscale_norm(x))))
        states, _ = self.gru(x.transpose(1, 2))
        w = torch.softmax(self.attention(states), dim=1)
        ctx = (w * states).sum(dim=1)
        return self.event_head(self.dropout(ctx)).reshape(len(x), self.forecast_steps, 6)


class ProsGaitNet(nn.Module):
    """Population-adapted model (AdaBN + GRL). The domain head is kept only so checkpoints load strictly."""

    def __init__(self):
        super().__init__()
        self.net = Encoder()
        _replace_bn(self.net)
        self.domain_head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
        self.set_domain("target")

    def set_domain(self, domain):
        for m in self.net.modules():
            if isinstance(m, DomainBatchNorm):
                m.domain = domain

    def forward(self, x):                       # returns logits [B, 10, 6]
        return self.net(x)


def load_model(checkpoint: str | Path):
    """Load a release file (models/*.pt), a training `best.pt` or a `personalized.pt`.

    Returns (model, thresholds or None). Inference uses the target (prosthesis-population) BN statistics.
    Release files carry their own thresholds; for other formats pass thresholds.json.
    """
    obj = torch.load(checkpoint, map_location="cpu", weights_only=False)
    thresholds = None
    if isinstance(obj, dict) and obj.get("format") == "prosgaitnet_release_v1":
        state, thresholds = obj["state_dict"], obj["thresholds"]
        if not (np.allclose(obj["scaler_mean"], SCALER_MEAN) and np.allclose(obj["scaler_std"], SCALER_STD)):
            raise ValueError("This model uses a different input scaler than the one built into this script.")
    elif isinstance(obj, dict) and "model_state_dict" in obj:
        state = obj["model_state_dict"]
    else:
        state = obj
    model = ProsGaitNet()
    model.load_state_dict(state, strict=True)
    return model.eval(), thresholds


# --------------------------------------------------------------------------- signal preparation
def resample_to_100hz(time_ms: np.ndarray, imu: np.ndarray):
    """Linear resampling to a 10-ms grid with vector magnitudes recomputed (Notebook 01, Cell 7).

    Returns (grid_ms, imu100 [N,16] float32, long_gap_intervals) where long_gap_intervals is a list of
    (start_ms, end_ms) original intervals longer than 30 ms.
    """
    time_ms = np.asarray(time_ms, dtype=np.float64)
    imu = np.asarray(imu, dtype=np.float64)
    dt = np.diff(time_ms)
    if np.any(dt <= 0) or not np.isfinite(imu).all():
        raise ValueError("Timestamps must increase strictly and IMU values must be finite.")
    steps = int(np.floor((time_ms[-1] - time_ms[0]) / STEP_MS + 1e-9))
    grid = time_ms[0] + np.arange(steps + 1) * STEP_MS
    out = np.column_stack([np.interp(grid, time_ms, imu[:, c]) for c in range(imu.shape[1])]).astype(np.float32)
    for off in (0, 8):
        out[:, off + 3] = np.linalg.norm(out[:, off:off + 3], axis=1)
        out[:, off + 7] = np.linalg.norm(out[:, off + 4:off + 7], axis=1)
    long = dt > LONG_GAP_MS + 1e-6
    gaps = list(zip(time_ms[:-1][long], time_ms[1:][long]))
    return grid, out, gaps


def _crosses_gap(gaps, t0, t1):
    return any(a < t1 and b > t0 for a, b in gaps)


def standardize(imu100: np.ndarray) -> np.ndarray:
    return ((imu100 - SCALER_MEAN) / SCALER_STD).astype(np.float32)


def read_csv(path):
    df = pd.read_csv(path)
    missing = set(FEATURE_COLUMNS + ["Time"]) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    # Notebook 01 stores the CSV channels as float32 before interpolating in float64; keep that rounding.
    return resample_to_100hz(df["Time"].to_numpy(), df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))


# --------------------------------------------------------------------------- personalization
def calibration_windows(grid, imu100, gaps, seconds=None):
    """Non-overlapping, gap-free 1-s raw windows from the start of a walk (Run 8, _publication_budget_calibration)."""
    limit = len(grid) if seconds is None else min(len(grid), int(seconds * FS))
    starts = np.arange(0, limit - HISTORY + 1, HISTORY)
    keep = [s for s in starts if not _crosses_gap(gaps, grid[s], grid[s + HISTORY - 1])]
    return np.stack([imu100[s:s + HISTORY] for s in keep]) if keep else np.empty((0, HISTORY, 16), np.float32)


@torch.no_grad()
def personalize(model: ProsGaitNet, raw_windows: np.ndarray) -> ProsGaitNet:
    """Re-estimate target BN statistics from unlabeled 1-s windows (rq3_recalibrate_bn); weights stay fixed.

    The study used ~90 s pooled over all speeds with the prosthesis in use (>= 2 windows required).
    """
    if len(raw_windows) < 2:
        raise ValueError("Personalization needs at least two gap-free 1-s windows.")
    layers = [m for m in model.modules() if isinstance(m, DomainBatchNorm)]
    momenta = [m.momentum for m in layers]
    model.eval()
    try:
        for m in layers:
            m.target_mean.zero_(); m.target_var.fill_(1); m.target_count.zero_()
            m.momentum = None                     # cumulative average over all windows
            m.train()
        for w in torch.from_numpy(standardize(raw_windows)).split(1):   # one window per forward pass
            model(w)
    finally:
        for m, mom in zip(layers, momenta):
            m.momentum = mom
        model.eval()
    return model


# --------------------------------------------------------------------------- forecasting and decoding
@torch.no_grad()
def forecast(model: ProsGaitNet, windows_std: np.ndarray, batch=256) -> np.ndarray:
    """Probabilities [N, 10, 6]; row h is the event probability at (last input time + 10*(h+1)) ms."""
    model.eval()
    parts = [torch.sigmoid(model(torch.from_numpy(c))).numpy() for c in np.array_split(windows_std, max(1, len(windows_std) // batch + 1)) if len(c)]
    return np.concatenate(parts) if parts else np.empty((0, HORIZON, 6), np.float32)


class EventDecoder:
    """Per 100-ms block: earliest argmax per event; accept if >= threshold and >= 100 ms after the last trigger."""

    def __init__(self, thresholds):
        self.thr = np.array([thresholds[e] for e in EVENTS], dtype=np.float64)
        self.reset()

    def reset(self):                              # call after any gap / discontinuity
        self.last = np.full(6, -np.inf)

    def step(self, probs_block: np.ndarray, t_last_input_ms: float):
        out = []
        pos = np.argmax(probs_block, axis=0)       # ties -> earliest bin
        for k in range(6):
            t = t_last_input_ms + STEP_MS * (pos[k] + 1)
            p = float(probs_block[pos[k], k])
            if p >= self.thr[k] and t - self.last[k] >= REFRACTORY_MS - 1e-8:
                self.last[k] = t
                out.append((EVENTS[k], t, p))
        return out


def predict_recording(model, thresholds, grid, imu100, gaps, min_start=0, return_probabilities=False):
    """Offline causal replay over one recording (windows every 100 ms; decoder resets across gaps).

    Returns an events DataFrame [event, time_ms, probability, issued_at_ms, lead_ms] and, if requested,
    (issue_times_ms [N], probabilities [N, 10, 6]).
    """
    columns = ["event", "time_ms", "probability", "issued_at_ms", "lead_ms"]
    starts = np.arange(min_start, len(grid) - (HISTORY + HORIZON) + 1, STRIDE)
    starts = np.array([s for s in starts if not _crosses_gap(gaps, grid[s], grid[s + HISTORY + HORIZON - 1])], int)
    if not len(starts):
        empty = pd.DataFrame(columns=columns)
        return (empty, np.empty(0), np.empty((0, HORIZON, 6))) if return_probabilities else empty
    probs = forecast(model, standardize(np.stack([imu100[s:s + HISTORY] for s in starts])))
    dec, rows, prev = EventDecoder(thresholds), [], None
    for s, p in zip(starts, probs):
        if prev is not None and s - prev != STRIDE:
            dec.reset()
        prev = s
        t_last = grid[s + HISTORY - 1]
        rows += [dict(event=e, time_ms=t, probability=q, issued_at_ms=t_last, lead_ms=t - t_last)
                 for e, t, q in dec.step(p, t_last)]
    events = pd.DataFrame(rows, columns=columns)
    if return_probabilities:
        return events, grid[starts + HISTORY - 1], probs
    return events


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", "--checkpoint", dest="model", required=True,
                    help="models/*.pt release file (or a training best.pt / personalized.pt)")
    ap.add_argument("--thresholds", help="thresholds.json (only for non-release checkpoints)")
    ap.add_argument("--calibrate", nargs="*", default=[], help="unlabeled walk CSV(s) of the same user for personalization")
    ap.add_argument("--calibrate-seconds", type=float, default=None, help="use only the first N s of each walk")
    ap.add_argument("--input", nargs="+", required=True, help="one or more recordings (study-format CSV)")
    ap.add_argument("--output", required=True, help="events CSV (all inputs combined; column 'trial')")
    ap.add_argument("--save-probabilities", help="optional .npz with the raw forecasts of the first input")
    ap.add_argument("--time-shift-ms", type=float, default=0.0,
                    help="subtract this from predicted event times (38 for calibrate_new_sensor.py --mode realtime)")
    ap.add_argument("--events", nargs="+", choices=EVENTS, default=EVENTS,
                    help="report only these events, e.g. --events HS P2 (the model still forecasts all six; "
                         "each event is decoded independently, so this does not change the kept events)")
    a = ap.parse_args()
    model, thresholds = load_model(a.model)
    if a.thresholds:
        thresholds = json.loads(Path(a.thresholds).read_text())
    if thresholds is None:
        raise SystemExit("This checkpoint has no thresholds; pass --thresholds thresholds.json")
    if a.calibrate:
        windows = np.concatenate([calibration_windows(*read_csv(p), seconds=a.calibrate_seconds) for p in a.calibrate])
        personalize(model, windows)
        print(f"Personalized with {len(windows)} s of gap-free walking.")
    else:
        print("No --calibrate walk: using the population BN statistics (personalization is recommended).")
    tables = []
    for i, path in enumerate(a.input):
        events, issue, probs = predict_recording(model, thresholds, *read_csv(path), return_probabilities=True)
        if a.time_shift_ms:                     # compensate the delay of a causal (real-time) filter
            events["time_ms"] -= a.time_shift_ms
            events["lead_ms"] -= a.time_shift_ms
        events = events[events["event"].isin(a.events)].reset_index(drop=True)
        tables.append(events.assign(trial=Path(path).name))
        if i == 0 and a.save_probabilities:
            np.savez_compressed(a.save_probabilities, issued_at_ms=issue, probabilities=probs, events=np.array(EVENTS))
        print(f"{Path(path).name}: {len(probs)} forecasts, {len(events)} events")
    pd.concat(tables, ignore_index=True).to_csv(a.output, index=False)
    print(f"Events written to {a.output}")


if __name__ == "__main__":
    main()

"""Deployment-style inference: raw CSV -> 100 Hz -> (optional personalization) -> 100-ms event forecasts.

Every step reproduces the publication pipeline (validated against the notebooks: identical resampling,
personalized BN statistics within 3e-6, probabilities within 3e-5, and identical decoded triggers):

* resampling ............... Notebook 01, Cell 7 `resample_recordings`
* input scaling ............ `ForecastWindowsV31.__getitem__` with the source-training scaler
* personalization .......... Run 9, Cell 9 `rq3_recalibrate_bn`
* calibration windows ...... Run 8, Cell 5 `_publication_budget_calibration`
* event decoding ........... Run 3, Cell 11 `_score_block_forecast_cutoffs`
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.personalization import rq3_recalibrate_bn
from src.models.loading import load_model
from src.utils.constants import FEATURE_COLUMNS, FS, INPUT_SAMPLES_V31, LABEL_COLUMNS, LONG_GAP_MS, STEP_MS, STRIDE_V31

REFRACTORY_MS = 100.0


@dataclass
class Trial:
    """One recording on the 100-Hz grid."""
    time_ms: np.ndarray            # [N] grid timestamps (ms)
    imu: np.ndarray                # [N, 16] float32, FEATURE_COLUMNS order, unscaled
    gaps: list                     # [(start_ms, end_ms)] original sampling intervals > 30 ms
    name: str = ''


def resample_to_100hz(time_ms, imu, name=''):
    """Linear resampling to a 10-ms grid; vector magnitudes recomputed after interpolation."""
    time_ms = np.asarray(time_ms, dtype=np.float64)
    imu = np.asarray(imu, dtype=np.float64)
    dt = np.diff(time_ms)
    if len(time_ms) < 2 or np.any(dt <= 0) or not np.isfinite(imu).all():
        raise ValueError(f'{name}: timestamps must increase strictly and values must be finite.')
    steps = int(np.floor((time_ms[-1] - time_ms[0]) / STEP_MS + 1e-9))
    grid = time_ms[0] + np.arange(steps + 1) * STEP_MS
    out = np.column_stack([np.interp(grid, time_ms, imu[:, c]) for c in range(imu.shape[1])]).astype(np.float32)
    for offset in (0, 8):
        out[:, offset + 3] = np.linalg.norm(out[:, offset:offset + 3], axis=1)
        out[:, offset + 7] = np.linalg.norm(out[:, offset + 4:offset + 7], axis=1)
    long = dt > LONG_GAP_MS + 1e-6
    return Trial(grid, out, list(zip(time_ms[:-1][long], time_ms[1:][long])), name)


def read_trial_csv(path):
    """Read a study-format CSV (`Time` in ms + the 16 FEATURE_COLUMNS) and resample it."""
    df = pd.read_csv(path)
    missing = set(FEATURE_COLUMNS + ['Time']) - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    # Notebook 01 stores channels as float32 before interpolating in float64; keep that rounding.
    return resample_to_100hz(df['Time'].to_numpy(), df[FEATURE_COLUMNS].to_numpy(dtype=np.float32), Path(path).name)


def load_prepared_trial(prepared_path, recording):
    """Load one recording from prepared_100hz as a Trial (already on the 100-Hz grid).

    `recording` may be the npz member ('target/012.npz') or the raw file name (or any unique suffix of it).
    Returns (trial, event_references DataFrame with exact annotated times).
    """
    from src.datasets.records import load_prepared_records, read_manifest

    entries = read_manifest(prepared_path)['recordings']
    matches = [e for e in entries if recording in (e['member'], e['recording_id']) or e['recording_id'].endswith(recording)]
    if len(matches) != 1:
        raise ValueError(f'{recording!r} matches {len(matches)} recordings in {prepared_path}')
    entry = matches[0]
    groups, _ = load_prepared_records(prepared_path)
    record = groups[entry['domain']][entry['recording_id']]
    long = record['original_interval_end_ms'] - record['original_interval_start_ms'] > LONG_GAP_MS + 1e-6
    gaps = list(zip(record['original_interval_start_ms'][long], record['original_interval_end_ms'][long]))
    name = entry['recording_id'].rsplit('/', 1)[-1]
    return Trial(record['time_ms'], record['imu'].astype(np.float32), gaps, name), record['event_references']


def _crosses_gap(gaps, t0, t1):
    return any(a < t1 and b > t0 for a, b in gaps)


def calibration_windows(trial, seconds=None):
    """Gap-free, non-overlapping raw 1-s windows from the start of an unlabeled walk."""
    limit = len(trial.time_ms) if seconds is None else min(len(trial.time_ms), int(round(seconds * FS)))
    starts = np.arange(0, limit - INPUT_SAMPLES_V31 + 1, INPUT_SAMPLES_V31)
    keep = [s for s in starts if not _crosses_gap(trial.gaps, trial.time_ms[s], trial.time_ms[s + INPUT_SAMPLES_V31 - 1])]
    if not keep:
        return np.empty((0, INPUT_SAMPLES_V31, len(FEATURE_COLUMNS)), np.float32)
    return np.stack([trial.imu[s:s + INPUT_SAMPLES_V31] for s in keep])


class EventDecoder:
    """Per 100-ms block: earliest argmax per event; emit if >= threshold and >= 100 ms after the last trigger."""

    def __init__(self, thresholds):
        self.thresholds = np.array([thresholds[e] for e in LABEL_COLUMNS], dtype=np.float64)
        self.reset()

    def reset(self):
        """Call after any discontinuity (gap or new recording)."""
        self.last = np.full(len(LABEL_COLUMNS), -np.inf)

    def step(self, block, t_last_input_ms):
        """block: [steps, 6] probabilities of one forecast; returns [(event, time_ms, probability)]."""
        block = np.asarray(block)[:10]
        positions = np.argmax(block, axis=0)
        events = []
        for k, event in enumerate(LABEL_COLUMNS):
            t = t_last_input_ms + STEP_MS * (positions[k] + 1)
            p = float(block[positions[k], k])
            if p >= self.thresholds[k] and t - self.last[k] >= REFRACTORY_MS - 1e-8:
                self.last[k] = t
                events.append((event, float(t), p))
        return events


class ProsGaitNetPredictor:
    """Load a model, optionally personalize it, and forecast gait events for trials."""

    def __init__(self, model_path, thresholds=None, device='cpu'):
        self.device = torch.device(device)
        self.model, self.meta = load_model(model_path, self.device)
        thresholds = thresholds if thresholds is not None else self.meta.get('thresholds')
        if thresholds is None:
            raise ValueError('Thresholds are required (release files include them; otherwise pass thresholds.json).')
        if isinstance(thresholds, (str, Path)):
            import json
            thresholds = json.loads(Path(thresholds).read_text())
        self.thresholds = {e: float(thresholds[e]) for e in LABEL_COLUMNS}
        self.mean = np.asarray(self.meta['scaler_mean'], np.float32)
        self.std = np.asarray(self.meta['scaler_std'], np.float32)
        self.domain = self.model.inference_domain

    def standardize(self, raw):
        return ((np.asarray(raw, np.float32) - self.mean) / self.std).astype(np.float32)

    def personalize(self, trials, seconds_per_trial=None):
        """Re-estimate target BN statistics from unlabeled walks (needs >= 2 gap-free 1-s windows)."""
        if not self.meta.get('population_bn'):
            raise ValueError('Personalization requires a model with population (domain-specific) BN.')
        windows = np.concatenate([calibration_windows(t, seconds_per_trial) for t in trials])
        if len(windows) < 2:
            raise ValueError('Personalization needs at least two gap-free 1-s windows.')
        rq3_recalibrate_bn(self.model, self.standardize(windows), 'target', self.device)
        return len(windows)

    @torch.no_grad()
    def forecast(self, windows_std, batch_size=256):
        """windows_std: [B, 100, 16] standardized -> probabilities [B, steps, 6]."""
        self.model.eval()
        out = []
        for start in range(0, len(windows_std), batch_size):
            x = torch.from_numpy(np.ascontiguousarray(windows_std[start:start + batch_size])).to(self.device)
            out.append(torch.sigmoid(self.model(x, self.domain)['event_logits']).float().cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 10, len(LABEL_COLUMNS)), np.float32)

    def predict_trial(self, trial, start_s=0.0):
        """Offline causal replay: one forecast every 100 ms. Returns (events DataFrame, forecasts dict)."""
        span = INPUT_SAMPLES_V31 + 10
        first = int(round(start_s * FS))
        starts = np.arange(first, len(trial.time_ms) - span + 1, STRIDE_V31)
        starts = np.array([s for s in starts if not _crosses_gap(trial.gaps, trial.time_ms[s], trial.time_ms[s + span - 1])],
                          dtype=int)
        columns = ['trial', 'event', 'time_ms', 'probability', 'issued_at_ms', 'lead_ms']
        if not len(starts):
            return pd.DataFrame(columns=columns), dict(starts=starts, probabilities=np.empty((0, 10, 6)))
        probs = self.forecast(self.standardize(np.stack([trial.imu[s:s + INPUT_SAMPLES_V31] for s in starts])))
        decoder, rows, previous = EventDecoder(self.thresholds), [], None
        for s, block in zip(starts, probs):
            if previous is not None and s - previous != STRIDE_V31:
                decoder.reset()
            previous = s
            issued = float(trial.time_ms[s + INPUT_SAMPLES_V31 - 1])
            for event, t, p in decoder.step(block, issued):
                rows.append(dict(trial=trial.name, event=event, time_ms=t, probability=p,
                                 issued_at_ms=issued, lead_ms=t - issued))
        forecasts = dict(starts=starts, issued_at_ms=trial.time_ms[starts + INPUT_SAMPLES_V31 - 1], probabilities=probs)
        return pd.DataFrame(rows, columns=columns), forecasts

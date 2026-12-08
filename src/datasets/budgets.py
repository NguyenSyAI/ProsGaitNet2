"""Label budgets (10/50/100 %) for target-only, joint supervised and JS + AdaBN + GRL training.

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import hashlib
import io
import json
import random
import time
import zipfile
from copy import copy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from src.datasets.splits import publication_datasets
from src.datasets.windows import gap_intersections_v31
from src.utils.constants import INPUT_SAMPLES_V31, LABEL_COLUMNS, SCORED_STEPS_V31


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 5, `_publication_budget_regions` (verbatim)
def _publication_budget_regions(records, names, budget):
    """Return recording-local half-open intervals in filename order within user."""
    users = sorted({records[name]['subject'] for name in names})
    allowed, labeled, validation, audit = {}, {}, {}, []
    # Original gaps longer than 30 ms are excluded from windows. Leave a
    # 30-ms fitting guard around validation so linear resampling cannot share
    # raw readings across the fitting and validation boundaries.
    guard = 3
    for user in users:
        ordered = sorted(name for name in names if records[name]['subject'] == user)
        total = sum(len(records[name]['time_ms']) for name in ordered)
        val_start = total * 8 // 100
        val_stop = total * 10 // 100
        prefix_stop = total * budget // 100
        offset = 0
        for name in ordered:
            record = records[name]
            length = len(record['time_ms'])
            left = min(length, max(0, val_start - offset))
            right = min(length, max(0, val_stop - offset))
            revealed = min(length, max(0, prefix_stop - offset))
            validation[name] = [(left, right)] if left < right else []
            if validation[name]:
                fit_ranges = [(0, max(0, left - guard)), (min(length, right + guard), length)]
            else:
                fit_ranges = [(0, length)]
            allowed[name] = [(a, b) for a, b in fit_ranges if a < b]
            labeled[name] = [(a, min(b, revealed)) for a, b in allowed[name] if a < min(b, revealed)]
            audit.append(dict(
                user=user, recording=name, speed=record.get('speed'),
                grid_samples=length, user_total_grid_samples=total,
                revealed_grid_samples=revealed, user_budget_grid_samples=prefix_stop,
                validation_grid_samples=right - left,
                labeled_fitting_grid_samples=sum(b - a for a, b in labeled[name]),
                allowed_fitting_regions=allowed[name], labeled_fitting_regions=labeled[name],
                validation_regions=validation[name],
                fitting_guard_grid_samples=length - (right - left) - sum(b - a for a, b in allowed[name]),
            ))
            offset += length
    return allowed, labeled, validation, audit


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 5, `_publication_budget_labels` (verbatim)
def _publication_budget_labels(records, signal_records, regions):
    """Regenerate soft labels separately within each authorized segment."""
    kernel = (0.1, 0.3, 0.7, 1.0, 0.7, 0.3, 0.1)
    views = {}
    for name, signal in signal_records.items():
        record = records[name]
        time = signal['time_ms']
        hard = np.zeros((len(time), len(LABEL_COLUMNS)), dtype=np.float32)
        soft = np.zeros_like(hard)
        exact = record['event_references']
        selected = []
        for left, right in regions[name]:
            hard[left:right] = record['event_hard'][left:right]
            centers, classes = np.nonzero(hard[left:right])
            centers += left
            for delta, weight in enumerate(kernel, start=-3):
                shifted = centers + delta
                valid = (left <= shifted) & (shifted < right)
                np.maximum.at(soft, (shifted[valid], classes[valid]), weight)
            ok = exact['original_time_ms'].ge(time[left] - 5)
            ok &= exact['original_time_ms'].lt(time[right - 1] + 5)
            selected.append(exact.loc[ok])
        refs = pd.concat(selected, ignore_index=True) if selected else exact.iloc[:0].copy()
        views[name] = dict(signal, event_hard=hard, event_soft=soft, event_references=refs)
    return views


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 5, `_publication_budget_windows` (verbatim)
def _publication_budget_windows(dataset, regions, *, records=None):
    """Retain gap-valid windows whose entire history and forecast fit a region."""
    view = copy(dataset)
    keep = np.zeros(len(dataset), dtype=bool)
    starts = dataset.index[:, 1]
    stops = starts + INPUT_SAMPLES_V31 + SCORED_STEPS_V31
    view.counts = []
    for number, name in enumerate(dataset.names):
        recording = dataset.index[:, 0] == number
        selected = np.zeros(len(dataset), dtype=bool)
        for left, right in regions[name]:
            selected |= recording & (starts >= left) & (stops <= right)
        keep |= selected
        view.counts.append(dict(dataset.counts[number], retained_windows=int(selected.sum())))
    view.index = dataset.index[keep]
    if records is not None:
        view.recordings = records
        view.include_labels = True
    return view


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 5, `_publication_budget_target_scaler` (verbatim)
def _publication_budget_target_scaler(records, regions):
    """Fit scaling using only authorized target fitting samples outside long gaps."""
    sums = np.zeros(16, dtype=np.float64)
    squared = np.zeros_like(sums)
    count = 0
    for name, ranges in regions.items():
        record = records[name]
        for left, right in ranges:
            eligible = ~record['long_gap_mask'][left:right]
            values = record['imu'][left:right][eligible].astype(np.float64)
            sums += values.sum(axis=0)
            squared += np.square(values).sum(axis=0)
            count += len(values)
    if not count:
        raise ValueError('Target-only scaling has no eligible labeled fitting samples.')
    mean = sums / count
    std = np.sqrt(np.maximum(squared / count - np.square(mean), 1e-12))
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError('Nonfinite target-only input scaling statistics.')
    return mean.astype(np.float32), std.astype(np.float32), count


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 5, `_publication_budget_validation_counts` (verbatim)
def _publication_budget_validation_counts(dataset):
    """Count exact reference events on the forecasted validation bins."""
    counts = dict.fromkeys(LABEL_COLUMNS, 0)
    for number, name in enumerate(dataset.names):
        record = dataset.recordings[name]
        time = record['time_ms']
        starts = dataset.index[dataset.index[:, 0] == number, 1]
        grid = np.zeros(len(time), dtype=bool)
        grid[(starts[:, None] + INPUT_SAMPLES_V31 + np.arange(SCORED_STEPS_V31)).ravel()] = True
        refs = record['event_references']
        bins = np.floor((refs['original_time_ms'].to_numpy() - time[0] + 5) / 10).astype(np.int64)
        inside = (bins >= 0) & (bins < len(time))
        kept = refs.loc[inside].iloc[np.flatnonzero(grid[bins[inside]])]
        for event, count in kept['event'].value_counts().items():
            counts[event] += int(count)
    if not all(counts.values()):
        raise ValueError(f'Target validation needs every event on eligible scoring support: {counts}')
    return counts


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 5, `_publication_budget_calibration` (verbatim)
def _publication_budget_calibration(records, fold):
    """Read gap-valid, nonoverlapping one-second histories from the Run 3 prefix."""
    windows = []
    audit = []
    for name in fold['test']:
        reserved = fold['prefix'][name]
        if not reserved:
            continue
        record = records[name]
        time = record['time_ms']
        starts = np.arange(0, reserved - INPUT_SAMPLES_V31 + 1, INPUT_SAMPLES_V31)
        ends = starts + INPUT_SAMPLES_V31 - 1
        keep = ~gap_intersections_v31(record, time[starts], time[ends])
        gap_counts = np.r_[0, np.cumsum(record['long_gap_mask'][:reserved])]
        keep &= gap_counts[ends + 1] == gap_counts[starts]
        windows.extend(record['imu'][start:start + INPUT_SAMPLES_V31] for start in starts[keep])
        audit.append(dict(recording=name, reserved_grid_samples=reserved,
                          valid_windows=int(keep.sum())))
    if len(windows) < 2:
        raise ValueError('Run 8 needs at least two gap-valid 1-s calibration windows.')
    return np.stack(windows), audit


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 5, `publication_budget_datasets` (verbatim)
def publication_budget_datasets(data, subject, budget):
    """Build the shared Run 8 10/50/100% target fit and validation design."""
    if budget not in (10, 50, 100):
        raise ValueError('Use one of the Run 8 label budgets: 10, 50, or 100 percent.')
    budget = int(budget)
    base = publication_datasets(data, subject)
    target = data['target']
    fold = data['folds'][subject]
    signal = base['target_train']
    allowed, labeled, validation, regions = _publication_budget_regions(target, signal.names, budget)
    fit_records = _publication_budget_labels(target, signal.recordings, labeled)
    validation_records = _publication_budget_labels(target, signal.recordings, validation)
    target_labeled = _publication_budget_windows(signal, labeled, records=fit_records)
    target_unlabeled = _publication_budget_windows(signal, allowed)
    validation_view = _publication_budget_windows(signal, validation, records=validation_records)
    if not all(map(len, (target_labeled, target_unlabeled, validation_view))):
        raise ValueError('The budgeted fitting and validation views must all contain eligible windows.')
    validation_counts = _publication_budget_validation_counts(validation_view)
    target_mean, target_std, target_samples = _publication_budget_target_scaler(target, labeled)

    test = base['test']
    target_only_train = copy(target_labeled)
    target_only_validation = copy(validation_view)
    target_only_test = copy(test)
    for target_only_view in (target_only_train, target_only_validation, target_only_test):
        target_only_view.mean, target_only_view.std = target_mean, target_std
    if test.names != target_only_test.names or not np.array_equal(test.index, target_only_test.index):
        raise ValueError('Target-only scaling changed the held-out scoring support.')
    calibration, prefix_audit = _publication_budget_calibration(target, fold)
    audit = dict(
        subject=subject, budget=budget, label_order='filename_within_user_then_grid_time',
        validation_percent_interval=[8, 10], validation_guard_grid_samples=3,
        target_label_window_qc='original_timestamp_gaps_only',
        target_label_construction='soft_kernel_from_authorized_hard_labels_per_region',
        recording_regions=regions, validation_event_counts=validation_counts,
        target_only_scaler=dict(mean=target_mean.tolist(), std=target_std.tolist(), samples=target_samples),
        held_out_calibration=prefix_audit,
        windows=dict(source_train=len(base['source_train']), source_validation=len(base['validation']),
                     target_labeled=len(target_labeled), target_unlabeled=len(target_unlabeled),
                     target_validation=len(validation_view), held_out_test=len(test)),
    )
    return dict(
        source_train=base['source_train'], source_validation=base['validation'],
        target_labeled=target_labeled, target_unlabeled=target_unlabeled, validation=validation_view,
        target_only_train=target_only_train, target_only_validation=target_only_validation,
        test=test, target_only_test=target_only_test,
        calibration=((calibration - data['mean']) / data['std']).astype(np.float32),
        target_only_calibration=((calibration - target_mean) / target_std).astype(np.float32),
        audit=audit,
    )

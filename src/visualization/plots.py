"""Figures for predictions and results."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from src.utils.constants import LABEL_COLUMNS

EVENT_COLORS = dict(zip(LABEL_COLUMNS, ['#1f4e79', '#2e86c1', '#17a589', '#d4ac0d', '#ca6f1e', '#a93226']))


def plot_trial_prediction(trial, events, forecasts, output, *, window_s=(5.0, 10.0), references=None):
    """Shank angular velocity (sensor 5), forecast event probabilities, and decoded triggers for a time window."""
    t0 = trial.time_ms[0]
    t = (trial.time_ms - t0) / 1000
    show = (t >= window_s[0]) & (t <= window_s[1])
    fig, axes = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[1.2, 1.4, 1]))
    for channel, label in ((4, 'gyro_x5'), (5, 'gyro_y5'), (6, 'gyro_z5')):
        axes[0].plot(t[show], trial.imu[show, channel], lw=1, label=label)
    axes[0].set_ylabel('Shank angular velocity (deg/s)')
    axes[0].legend(ncol=3, frameon=False, fontsize=8, loc='upper right')

    issued = (forecasts['issued_at_ms'] - t0) / 1000
    probs = forecasts['probabilities']
    for k, event in enumerate(LABEL_COLUMNS):
        times = issued[:, None] + np.arange(1, probs.shape[1] + 1)[None, :] * 0.01
        mask = (times >= window_s[0]) & (times <= window_s[1])
        axes[1].plot(times[mask], probs[:, :, k][mask], '.', ms=2, color=EVENT_COLORS[event], label=event)
    axes[1].set_ylabel('Forecast probability')
    axes[1].set_ylim(0, 1)
    axes[1].legend(ncol=6, frameon=False, fontsize=8, loc='upper right', markerscale=4)

    for k, event in enumerate(LABEL_COLUMNS):
        sel = events[events['event'].eq(event)]
        ts = (sel['time_ms'].to_numpy() - t0) / 1000
        ts = ts[(ts >= window_s[0]) & (ts <= window_s[1])]
        axes[2].vlines(ts, k + 0.1, k + 0.9, color=EVENT_COLORS[event], lw=2)
        if references is not None:
            ref = (references.loc[references['event'].eq(event), 'original_time_ms'].to_numpy() - t0) / 1000
            ref = ref[(ref >= window_s[0]) & (ref <= window_s[1])]
            axes[2].plot(ref, np.full(len(ref), k + 0.5), 'kx', ms=5)
    axes[2].set_yticks(np.arange(len(LABEL_COLUMNS)) + 0.5, LABEL_COLUMNS)
    axes[2].set_ylabel('Triggers' + (' (x = reference)' if references is not None else ''))
    axes[2].set_xlabel('Time in recording (s)')
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle(trial.name, fontsize=10)
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def plot_tolerance_curve(summary, output, *, label_column='experiment', metric='event_macro_f1_mean'):
    """F1 versus matching tolerance for each configuration in an `equal_user_summary` table."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, frame in summary.groupby(label_column):
        frame = frame.sort_values('tolerance_ms')
        ax.plot(frame['tolerance_ms'], frame[metric], marker='o', label=str(label))
    ax.axvline(50, ls=':', color='gray')
    ax.set(xlabel='Matching tolerance (ms)', ylabel='Event macro F1', ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output

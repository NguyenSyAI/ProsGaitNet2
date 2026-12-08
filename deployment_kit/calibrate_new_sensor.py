"""Calibrate a NEW foot + shank IMU system so that its signals match the ProsGaitNet training data.

The model was trained on a specific sensor system and preprocessing (see instruction.pdf):
  foot IMU = "sensor 4", shank IMU = "sensor 5"; acceleration in g, angular velocity in deg/s; the original
  accelerometers saturated at +/-2 g; every axis was low-pass filtered with a ZERO-PHASE 4th-order Butterworth
  filter at 4.25 Hz (applied forward and backward, i.e. offline); then resampled to 100 Hz.

A different system differs in units, axis orientation, gyro sign convention, sampling rate, range and filtering.
This tool learns the orientation from a short walking recording of the NEW system (>= 20 gait cycles of steady
walking; RAW, unfiltered signals; no labels) and converts any new recording into exactly the model's input format:

  raw new data -> units (g, deg/s) -> 100 Hz -> rotation/sign into the study axes -> clip acc to +/-2 g
               -> low-pass filter -> |acc|, |gyro| -> 16-channel CSV for prosgaitnet_infer.py

Orientation fit: the average gait cycle of the new system (cycles found from rotation-invariant magnitudes, aligned
in time to the reference cycle) is matched to the training-data average cycle with an orthogonal Procrustes fit per
sensor: acc_ref ~= Q @ acc_new and gyro_ref ~= s * Q @ gyro_new (Q may be a rotation or reflection, s = +/-1).

Filter modes (stored in the calibration file, chosen with --mode):
  offline   zero-phase Butterworth 4th order 4.25 Hz = identical to the training data (needs the whole recording,
            NOT usable sample-by-sample in real time). Use for offline analysis and for validating the calibration.
  realtime  causal Butterworth 2nd order 6 Hz; predicted event times must be shifted back by 38 ms
            (prosgaitnet_infer.py --time-shift-ms 38). Tested on held-out recordings: F1 slightly lower than offline,
            events still forecast ~10-20 ms before they occur (offline: ~50-60 ms). See instruction.pdf, Section 8.
  none      no filtering (only if your system already applies the study filter).

Usage
-----
  python calibrate_new_sensor.py fit --input new_walk.csv --time-column t_ms \
      --foot-acc ax_f ay_f az_f --foot-gyro gx_f gy_f gz_f --shank-acc ax_s ay_s az_s --shank-gyro gx_s gy_s gz_s \
      --out calibration.json --report calibration_report.png [--mode offline|realtime]
  python calibrate_new_sensor.py apply --calibration calibration.json --input new_trial.csv --out new_trial_prosgaitnet.csv
  python prosgaitnet_infer.py --model models/prosgaitnet_seed42_heldout-T02.pt --input new_trial_prosgaitnet.csv ...

The time column must be in milliseconds (use --time-scale 1000 if it is in seconds).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, lfilter

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'reference_templates.npz'
G = 9.80665
FS = 100
ACC_CLIP_G = 2.0                                       # original accelerometer full-scale range
FILTERS = {
    'offline': dict(order=4, cutoff_hz=4.25, zero_phase=True, event_time_shift_ms=0.0),
    'realtime': dict(order=2, cutoff_hz=6.0, zero_phase=False, event_time_shift_ms=38.0),
    'none': dict(order=0, cutoff_hz=None, zero_phase=False, event_time_shift_ms=0.0),
}
STUDY_COLUMNS = [f'{k}{s}' for s in (5, 4) for k in
                 ('acc_x', 'acc_y', 'acc_z', 'norm_acc', 'gyro_x', 'gyro_y', 'gyro_z', 'norm_gyro')]
IDX = {'shank': {'acc': [0, 1, 2], 'gyro': [4, 5, 6]}, 'foot': {'acc': [8, 9, 10], 'gyro': [12, 13, 14]}}


# ----------------------------------------------------------------------------------------------- signal helpers
def detect_units(acc, gyro):
    """Return (acc_factor, gyro_factor, notes) converting to g and deg/s."""
    acc_norm = np.median(np.linalg.norm(acc, axis=1))
    gyro_p99 = np.percentile(np.linalg.norm(gyro, axis=1), 99)
    notes = []
    # Walking: median |a| ~1.0-1.6 g on shank/foot (training data 1.03-1.42 g), i.e. ~10-16 m/s^2.
    if 4.0 < acc_norm < 30.0:
        acc_f = 1 / G; notes.append(f'acceleration looks like m/s^2 (median |a| = {acc_norm:.2f}); converting to g')
    elif 0.4 < acc_norm < 3.0:
        acc_f = 1.0; notes.append(f'acceleration looks like g (median |a| = {acc_norm:.2f})')
    else:
        raise ValueError(f'Cannot infer acceleration units (median |a| = {acc_norm:.3f}). Use --acc-scale.')
    if gyro_p99 < 30:
        gyro_f = 180 / np.pi; notes.append(f'angular velocity looks like rad/s (99th pct |w| = {gyro_p99:.2f}); converting to deg/s')
    elif gyro_p99 > 80:
        gyro_f = 1.0; notes.append(f'angular velocity looks like deg/s (99th pct |w| = {gyro_p99:.0f})')
    else:
        raise ValueError(f'Cannot infer gyro units (99th pct |w| = {gyro_p99:.2f}). Use --gyro-scale.')
    return acc_f, gyro_f, notes


def resample(time_ms, values):
    """Linear resampling to a 10-ms grid (same method as the training data)."""
    time_ms = np.asarray(time_ms, float)
    order = np.argsort(time_ms)
    time_ms, values = time_ms[order], np.asarray(values, float)[order]
    keep = np.r_[True, np.diff(time_ms) > 0]
    time_ms, values = time_ms[keep], values[keep]
    grid = time_ms[0] + np.arange(int(np.floor((time_ms[-1] - time_ms[0]) / 10 + 1e-9)) + 1) * 10.0
    return grid, np.column_stack([np.interp(grid, time_ms, values[:, c]) for c in range(values.shape[1])])


def lowpass(x, mode):
    spec = FILTERS[mode]
    if not spec['order']:
        return x
    b, a = butter(spec['order'], spec['cutoff_hz'], fs=FS)
    return filtfilt(b, a, x, axis=0) if spec['zero_phase'] else lfilter(b, a, x, axis=0)


def smooth(x, w=7):
    return np.convolve(x, np.ones(w) / w, mode='same')


def stride_period(signal):
    x = signal - signal.mean()
    ac = np.correlate(x, x, mode='full')[len(x) - 1:]
    lo, hi = 60, min(200, len(ac) - 1)
    return lo + int(np.argmax(ac[lo:hi]))


def segment_cycles(foot_gyro_norm, shank_gyro_norm):
    """Cycles between consecutive maxima of the combined angular-speed envelope (one per stride)."""
    env = smooth(foot_gyro_norm + shank_gyro_norm, 9)
    period = stride_period(env)
    peaks, _ = find_peaks(env, distance=int(0.7 * period), prominence=0.3 * (np.percentile(env, 95) - np.percentile(env, 5)))
    cycles = [(a, b) for a, b in zip(peaks[:-1], peaks[1:]) if 0.75 * period <= b - a <= 1.25 * period]
    return cycles, period


def cycle_template(x, cycles, n=101):
    out = []
    for a, b in cycles:
        seg = x[a:b + 1]
        t = np.linspace(0, 1, len(seg))
        out.append(np.column_stack([np.interp(np.linspace(0, 1, n), t, seg[:, c]) for c in range(seg.shape[1])]))
    return np.median(np.stack(out), axis=0)


def circular_shift_to(reference, candidate):
    n = len(reference)
    def z(a): return (a - a.mean(0)) / (a.std(0) + 1e-9)
    r, c = z(reference), z(candidate)
    scores = [np.sum(r * np.roll(c, -k, axis=0)) for k in range(n)]
    return int(np.argmax(scores)), float(np.max(scores) / (n * r.shape[1]))


def procrustes(ref, new):
    """Orthogonal Q (det +/-1) minimizing ||ref - new @ Q.T|| for row-vector samples."""
    u, _, vt = np.linalg.svd(ref.T @ new)
    return u @ vt


# ----------------------------------------------------------------------------------------------- conversion
def load_columns(path, columns, time_scale):
    df = pd.read_csv(path)
    names = [columns['time_column']] + [c for key in ('foot_acc', 'foot_gyro', 'shank_acc', 'shank_gyro') for c in columns[key]]
    missing = [c for c in names if c not in df.columns]
    if missing:
        raise ValueError(f'{path}: missing columns {missing}. Available: {list(df.columns)}')
    t = df[columns['time_column']].to_numpy(float) * time_scale
    return t, {k: df[columns[k]].to_numpy(float) for k in ('foot_acc', 'foot_gyro', 'shank_acc', 'shank_gyro')}


def convert(calibration, time_ms, raw, mode=None):
    """Raw new-system arrays -> study-format DataFrame (Time + 16 channels) on the 100-Hz grid."""
    mode = mode or calibration['mode']
    blocks = []
    for sensor in ('foot', 'shank'):
        c = calibration['sensors'][sensor]
        blocks += [raw[f'{sensor}_acc'] * c['acc_scale_to_g'], raw[f'{sensor}_gyro'] * c['gyro_scale_to_deg_s']]
    grid, x = resample(time_ms, np.column_stack(blocks))
    out = {'Time': grid}
    for i, (sensor, n) in enumerate((('foot', 4), ('shank', 5))):
        c = calibration['sensors'][sensor]
        q = np.asarray(c['rotation'])
        a = np.clip(x[:, 6 * i:6 * i + 3] @ q.T, -calibration['acc_clip_g'], calibration['acc_clip_g'])
        w = c['gyro_sign'] * x[:, 6 * i + 3:6 * i + 6] @ q.T
        a, w = lowpass(a, mode), lowpass(w, mode)
        for k, axis in enumerate('xyz'):
            out[f'acc_{axis}{n}'], out[f'gyro_{axis}{n}'] = a[:, k], w[:, k]
        out[f'norm_acc{n}'], out[f'norm_gyro{n}'] = np.linalg.norm(a, axis=1), np.linalg.norm(w, axis=1)
    return pd.DataFrame(out)[['Time'] + STUDY_COLUMNS]


def fit(args):
    ref = np.load(REFERENCE)
    reference = ref[f'{args.reference}_mean']                        # [101, 16] HS-to-HS template, study units/frame
    columns = dict(time_column=args.time_column, foot_acc=args.foot_acc, foot_gyro=args.foot_gyro,
                   shank_acc=args.shank_acc, shank_gyro=args.shank_gyro)
    t, raw = load_columns(args.input, columns, args.time_scale)
    report = {'input': str(args.input), 'reference_cohort': args.reference, 'notes': []}
    dt = np.diff(t)
    report['input_sampling_hz'] = round(float(1000 / np.median(dt[dt > 0])), 2)
    if report['input_sampling_hz'] < 80:
        report['notes'].append('WARNING: sampling rate below 80 Hz; the training data were recorded at ~83-100 Hz.')

    scales = {}
    for sensor in ('foot', 'shank'):
        if args.acc_scale and args.gyro_scale:
            fa, fg, notes = args.acc_scale, args.gyro_scale, ['units given by the user']
        else:
            fa, fg, notes = detect_units(raw[f'{sensor}_acc'], raw[f'{sensor}_gyro'])
        scales[sensor] = (fa, fg)
        report['notes'] += [f'{sensor}: {n}' for n in notes]

    # 100 Hz, study filter (zero-phase, as in the training data) in the NEW sensor frame; filtering commutes with rotation
    grid, x = resample(t, np.column_stack([raw['foot_acc'] * scales['foot'][0], raw['foot_gyro'] * scales['foot'][1],
                                           raw['shank_acc'] * scales['shank'][0], raw['shank_gyro'] * scales['shank'][1]]))
    x = lowpass(x, 'offline')
    foot_acc, foot_gyro, shank_acc, shank_gyro = x[:, 0:3], x[:, 3:6], x[:, 6:9], x[:, 9:12]

    cycles, period = segment_cycles(np.linalg.norm(foot_gyro, axis=1), np.linalg.norm(shank_gyro, axis=1))
    report.update(stride_period_s=period / FS, cycles_used=len(cycles))
    if len(cycles) < 10:
        raise ValueError(f'Only {len(cycles)} clean gait cycles found; record at least 20 cycles of steady walking.')

    new = cycle_template(x, cycles)
    mags_new = np.column_stack([np.linalg.norm(new[:, i:i + 3], axis=1) for i in (0, 3, 6, 9)])
    shift, score = circular_shift_to(reference[:, [11, 15, 3, 7]], mags_new)
    new = np.roll(new, -shift, axis=0)
    report.update(cycle_alignment_shift_percent=shift, magnitude_alignment_score=round(score, 3))

    calibration = {'format': 'prosgaitnet_sensor_calibration_v2', 'reference_cohort': args.reference, 'mode': args.mode,
                   'filter': FILTERS[args.mode], 'acc_clip_g': ACC_CLIP_G, 'time_scale': args.time_scale,
                   'columns': columns, 'sensors': {}}
    aligned = np.zeros_like(reference)
    for sensor, (ai, gi) in (('foot', (0, 3)), ('shank', (6, 9))):
        ra, rg = reference[:, IDX[sensor]['acc']], reference[:, IDX[sensor]['gyro']]
        na, ng = new[:, ai:ai + 3], new[:, gi:gi + 3]
        wa, wg = 1 / ra.std(), 1 / rg.std()                          # balance g and deg/s
        best = None
        for s in (1.0, -1.0):
            q = procrustes(np.vstack([ra * wa, rg * wg]), np.vstack([na * wa, s * ng * wg]))
            resid = np.linalg.norm(ra - na @ q.T) * wa + np.linalg.norm(rg - s * ng @ q.T) * wg
            if best is None or resid < best[0]:
                best = (resid, q, s)
        _, q, s = best
        ta, tg = na @ q.T, s * ng @ q.T
        corr = [float(np.corrcoef(ta[:, k], ra[:, k])[0, 1]) for k in range(3)] + \
               [float(np.corrcoef(tg[:, k], rg[:, k])[0, 1]) for k in range(3)]
        nearest = np.round(q).astype(int)
        is_perm = np.allclose(np.abs(nearest).sum(0), 1) and np.allclose(np.abs(nearest).sum(1), 1)
        deviation = (float(np.degrees(np.arccos(np.clip((np.trace(nearest.T @ q) - 1) / 2, -1, 1))))
                     if is_perm and np.linalg.det(nearest) * np.linalg.det(q) > 0 else None)
        calibration['sensors'][sensor] = dict(
            acc_scale_to_g=scales[sensor][0], gyro_scale_to_deg_s=scales[sensor][1], rotation=np.round(q, 6).tolist(),
            gyro_sign=s, determinant=round(float(np.linalg.det(q)), 3),
            nearest_axis_mapping=nearest.tolist() if is_perm else None,
            deviation_from_axis_mapping_deg=None if deviation is None else round(deviation, 1),
            template_correlation=dict(zip(['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z'], np.round(corr, 3).tolist())))
        aligned[:, IDX[sensor]['acc']], aligned[:, IDX[sensor]['gyro']] = ta, tg

    weighted = {}
    for sensor in ('foot', 'shank'):
        for kind in ('acc', 'gyro'):
            k = IDX[sensor][kind]
            var = reference[:, k].var(0)
            r = np.array([calibration['sensors'][sensor]['template_correlation'][f'{kind}_{a}'] for a in 'xyz'])
            weighted[f'{sensor}_{kind}'] = round(float((var * r).sum() / var.sum()), 3)
    report['variance_weighted_correlation'] = weighted
    worst = min(weighted.values())
    report['verdict'] = ('GOOD: the calibrated signals follow the training-data gait pattern (weighted r >= 0.85)' if worst >= 0.85 else
                         'CHECK: partial match (0.6 <= weighted r < 0.85); inspect the report figure and sensor placement' if worst >= 0.6 else
                         'POOR: the new signals do not match the training data; check sensor placement, side and column names')

    converted = convert(calibration, t, raw, mode='offline')
    lo, hi = ref[f'{args.reference}_p001'], ref[f'{args.reference}_p999']
    vals = converted[STUDY_COLUMNS].to_numpy()
    report['percent_samples_outside_training_0.1-99.9pct_range'] = {
        c: round(float(np.mean((vals[:, k] < lo[k]) | (vals[:, k] > hi[k])) * 100), 2) for k, c in enumerate(STUDY_COLUMNS)}
    report['calibration'] = calibration['sensors']
    calibration['fit_report'] = {k: report[k] for k in ('stride_period_s', 'cycles_used', 'variance_weighted_correlation', 'verdict')}
    Path(args.out).write_text(json.dumps(calibration, indent=2))
    Path(args.out).with_suffix('.report.json').write_text(json.dumps(report, indent=2))
    if args.report:
        plot_report(reference, aligned, args.report)
    print(json.dumps({k: report[k] for k in ('notes', 'input_sampling_hz', 'stride_period_s', 'cycles_used',
                                             'variance_weighted_correlation', 'verdict')}, indent=2))
    for sensor, c in calibration['sensors'].items():
        print(f"{sensor}: gyro_sign={c['gyro_sign']:+.0f} det={c['determinant']:+.0f} nearest axis mapping={c['nearest_axis_mapping']}"
              f" (off by {c['deviation_from_axis_mapping_deg']} deg) | template r = {c['template_correlation']}")
    print(f"Saved {args.out} (+ .report.json). Mode '{args.mode}': filter {FILTERS[args.mode]}")
    if FILTERS[args.mode]['event_time_shift_ms']:
        print(f"REMEMBER: run prosgaitnet_infer.py with --time-shift-ms {FILTERS[args.mode]['event_time_shift_ms']:g}")
    return calibration


def apply(args):
    calibration = json.loads(Path(args.calibration).read_text())
    mode = args.mode or calibration['mode']
    t, raw = load_columns(args.input, calibration['columns'], calibration['time_scale'])
    out = convert(calibration, t, raw, mode)
    out.to_csv(args.out, index=False)
    shift = FILTERS[mode]['event_time_shift_ms']
    print(f'Wrote {args.out} ({len(out)} rows, 100 Hz) in ProsGaitNet format (Time ms; acc g; gyro deg/s; filter mode {mode}).'
          + (f' Use prosgaitnet_infer.py --time-shift-ms {shift:g}.' if shift else ''))


def plot_report(reference, aligned, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 3, figsize=(12, 9), sharex=True)
    x = np.arange(101)
    for row, (sensor, kind, unit) in enumerate((('foot', 'acc', 'g'), ('foot', 'gyro', 'deg/s'), ('shank', 'acc', 'g'),
                                               ('shank', 'gyro', 'deg/s'))):
        for col, axis in enumerate('xyz'):
            k = IDX[sensor][kind][col]
            ax = axes[row, col]
            ax.plot(x, reference[:, k], color='0.4', lw=2, label='training data (mean cycle)')
            ax.plot(x, aligned[:, k], color='tab:red', lw=1.5, label='new system after calibration')
            ax.set_title(f'{sensor} {kind}_{axis}{4 if sensor == "foot" else 5} ({unit})', fontsize=9)
            ax.grid(alpha=.2)
    for ax in axes[-1]:
        ax.set_xlabel('% gait cycle (0 = heel strike)')
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fit', help='learn the calibration from a walking recording of the new system (raw signals)')
    f.add_argument('--input', required=True)
    f.add_argument('--time-column', required=True)
    f.add_argument('--time-scale', type=float, default=1.0, help='multiply the time column by this to get ms (1000 for s)')
    for name in ('foot-acc', 'foot-gyro', 'shank-acc', 'shank-gyro'):
        f.add_argument(f'--{name}', nargs=3, required=True, metavar=('X', 'Y', 'Z'))
    f.add_argument('--acc-scale', type=float, help='factor converting acceleration to g (skip auto-detection)')
    f.add_argument('--gyro-scale', type=float, help='factor converting angular velocity to deg/s (skip auto-detection)')
    f.add_argument('--reference', choices=['target', 'source'], default='target',
                   help='match the prosthesis-user (target, default) or unimpaired (source) training data')
    f.add_argument('--mode', choices=list(FILTERS), default='offline', help='filter used when converting recordings')
    f.add_argument('--out', default='calibration.json')
    f.add_argument('--report', default='calibration_report.png')
    a = sub.add_parser('apply', help='convert a recording of the new system to ProsGaitNet format')
    a.add_argument('--calibration', required=True)
    a.add_argument('--input', required=True)
    a.add_argument('--out', required=True)
    a.add_argument('--mode', choices=list(FILTERS), help='override the filter mode stored in the calibration')
    args = ap.parse_args()
    fit(args) if args.command == 'fit' else apply(args)


if __name__ == '__main__':
    main()

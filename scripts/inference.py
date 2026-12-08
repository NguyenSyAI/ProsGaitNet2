"""Forecast gait events for one or many recordings with a pretrained ProsGaitNet model.

Input: study-format CSV files (`Time` in ms + the 16 IMU channels, see docs/inference.md).
Output per trial: <out>/<trial>_events.csv (+ optional _forecasts.npz and _plot.png) and a combined events.csv.

Examples
--------
# single trial, with personalization on ~90 s of the same user's unlabeled walking
python scripts/inference.py --model pretrained_models/prosgaitnet_seed42_heldout-T02.pt \
    --input my_walk.csv --calibrate calibration_walk.csv --calibrate-seconds 90 --out outputs/

# batch prediction for every CSV in a folder
python scripts/inference.py --model pretrained_models/prosgaitnet_seed42_heldout-T02.pt \
    --input recordings/ --calibrate calib/*.csv --calibrate-seconds 10 --out outputs/ --plot
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

import _common  # noqa: F401  (adds the repository root to sys.path)
from src.inference import ProsGaitNetPredictor, read_trial_csv
from src.utils.seed import get_device


def expand(patterns):
    files = []
    for pattern in patterns:
        p = Path(pattern)
        if p.is_dir():
            files += sorted(p.rglob('*.csv'))
        else:
            files += sorted(Path(f) for f in glob.glob(pattern)) or [p]
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True, help='release .pt, training best.pt, or personalized.pt')
    ap.add_argument('--thresholds', help='thresholds.json (only needed for training checkpoints)')
    ap.add_argument('--input', nargs='+', required=True, help='CSV files, folders or glob patterns')
    ap.add_argument('--calibrate', nargs='*', default=[], help='unlabeled walk CSV(s) of the same user')
    ap.add_argument('--calibrate-seconds', type=float, default=None,
                    help='use only the first N s of each calibration CSV (paper: 10 s per profile, 90 s pooled)')
    ap.add_argument('--start-s', type=float, default=0.0, help='skip the first N s of each input trial')
    ap.add_argument('--out', default='outputs')
    ap.add_argument('--save-forecasts', action='store_true', help='also save the raw [N, 10, 6] probabilities')
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()

    predictor = ProsGaitNetPredictor(args.model, args.thresholds, get_device(args.device))
    print(f"Model: {args.model} | {predictor.meta['architecture']} | population BN={predictor.meta['population_bn']} "
          f"| thresholds={predictor.thresholds}", flush=True)
    if args.calibrate:
        used = predictor.personalize([read_trial_csv(p) for p in expand(args.calibrate)], args.calibrate_seconds)
        print(f'Personalized with {used} s of gap-free walking.', flush=True)
    elif predictor.meta['population_bn']:
        print('No --calibrate walk given: using the population AdaBN statistics (no personalization).', flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = []
    for path in expand(args.input):
        trial = read_trial_csv(path)
        events, forecasts = predictor.predict_trial(trial, start_s=args.start_s)
        stem = Path(path).stem
        events.to_csv(out / f'{stem}_events.csv', index=False)
        if args.save_forecasts:
            np.savez_compressed(out / f'{stem}_forecasts.npz', **forecasts, event_columns=np.array(list(predictor.thresholds)))
        if args.plot:
            from src.visualization import plot_trial_prediction
            duration = (trial.time_ms[-1] - trial.time_ms[0]) / 1000
            start = min(max(args.start_s, 5.0), max(duration - 5.0, 0.0))
            plot_trial_prediction(trial, events, forecasts, out / f'{stem}_plot.png', window_s=(start, start + 5.0))
        counts = events['event'].value_counts().reindex(list(predictor.thresholds), fill_value=0)
        print(f'{stem}: {len(forecasts["starts"]):,} forecasts | ' + ' '.join(f'{k}={v}' for k, v in counts.items()),
              flush=True)
        tables.append(events)
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(out / 'events.csv', index=False)
        print(f'Wrote {out / "events.csv"}', flush=True)


if __name__ == '__main__':
    main()

"""Example 1: forecast gait events for one recording of a new prosthesis user.

The released model `prosgaitnet_seed42_heldout-T02.pt` never saw labels or data of user T02 during training.
We personalize it on 90 s of T02's unlabeled walking with the Pro-Flex prosthesis (normal speed), then forecast
events in T02's slow-speed Pro-Flex recording and compare them with the annotated events.

    python examples/01_single_trial_prediction.py
    python examples/01_single_trial_prediction.py --input my_trial.csv --calibrate my_walk.csv   # your own CSVs
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.decoding import match_event_times  # noqa: E402
from src.inference import ProsGaitNetPredictor, load_prepared_trial, read_trial_csv  # noqa: E402
from src.utils.constants import LABEL_COLUMNS  # noqa: E402
from src.visualization import plot_trial_prediction  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='pretrained_models/prosgaitnet_seed42_heldout-T02.pt')
ap.add_argument('--prepared', default='data/prepared_100hz')
ap.add_argument('--input', help='your own CSV (otherwise a T02 recording from prepared_100hz)')
ap.add_argument('--calibrate', help='your own unlabeled walk CSV for personalization')
ap.add_argument('--out', default='outputs/example_01')
args = ap.parse_args()

predictor = ProsGaitNetPredictor(args.model, device='cpu')
references = None
if args.input:
    trial = read_trial_csv(args.input)
    calibration = read_trial_csv(args.calibrate) if args.calibrate else None
else:
    trial, references = load_prepared_trial(args.prepared, 'data2/target_data2/imu_2026_My_pros_slow_1.csv')
    calibration, _ = load_prepared_trial(args.prepared, 'data2/target_data2/imu_2026_My_pros_normal1.csv')

if calibration is not None:
    used = predictor.personalize([calibration], seconds_per_trial=90)
    print(f'Personalized on {used} s of unlabeled walking ({calibration.name}).')

events, forecasts = predictor.predict_trial(trial, start_s=10.0)
print(f'{trial.name}: {len(forecasts["starts"])} forecasts (one per 100 ms), {len(events)} predicted events')
print(events.head(8).to_string(index=False))

if references is not None:   # compare with the annotated events (illustration; the paper's scoring is in evaluate.py)
    scored = references[references.original_time_ms.between(forecasts['issued_at_ms'][0], forecasts['issued_at_ms'][-1])]
    print('\nEvent   F1(+/-50 ms)  mean |error| (ms)  mean lead (ms)')
    for event in LABEL_COLUMNS:
        pred = events.loc[events.event.eq(event), 'time_ms'].to_numpy()
        ref = np.sort(scored.loc[scored.event.eq(event), 'original_time_ms'].to_numpy())
        pairs, extra, missed = match_event_times(pred, ref, 50)
        f1 = 2 * len(pairs) / max(2 * len(pairs) + len(extra) + len(missed), 1)
        err = np.mean([abs(pred[i] - ref[j]) for i, j in pairs]) if pairs else float('nan')
        lead = events.loc[events.event.eq(event), 'lead_ms'].mean()
        print(f'{event:<6}  {f1:12.3f}  {err:17.1f}  {lead:14.1f}')

Path(args.out).mkdir(parents=True, exist_ok=True)
events.to_csv(Path(args.out) / 'events.csv', index=False)
plot_trial_prediction(trial, events, forecasts, Path(args.out) / 'prediction.png', window_s=(20, 25), references=references)
print(f'\nSaved {args.out}/events.csv and prediction.png')

"""Example 2: batch prediction for all recordings of one user, following the paper's personalization protocol.

For held-out user T02, the first 10 s of the first recording of each of the 9 prosthesis-speed profiles are
pooled as the unlabeled personalization walk (nominally 90 s). All recordings are then predicted, skipping those
10-s prefixes, and per-recording event counts and F1 are written to a CSV.

    python examples/02_batch_prediction.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.records import read_manifest  # noqa: E402
from src.evaluation.decoding import match_event_times  # noqa: E402
from src.inference import ProsGaitNetPredictor, load_prepared_trial  # noqa: E402
from src.utils.constants import LABEL_COLUMNS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='pretrained_models/prosgaitnet_seed42_heldout-T02.pt')
ap.add_argument('--prepared', default='data/prepared_100hz')
ap.add_argument('--user', default='target_data2', help='code id of the held-out user (target_data1..3)')
ap.add_argument('--out', default='outputs/example_02')
args = ap.parse_args()

entries = sorted((e for e in read_manifest(args.prepared)['recordings']
                  if e['domain'] == 'target' and e['metadata']['subject'] == args.user), key=lambda e: e['recording_id'])
first_of_profile = {}
for e in entries:                                   # filename order, as in the paper
    first_of_profile.setdefault((e['device_condition'], e['metadata']['speed']), e['member'])

predictor = ProsGaitNetPredictor(args.model, device='cpu')
calibration = [load_prepared_trial(args.prepared, m)[0] for m in first_of_profile.values()]
used = predictor.personalize(calibration, seconds_per_trial=10)
print(f'Personalized with {used} s pooled from {len(calibration)} prosthesis-speed profiles')

rows, all_events = [], []
for e in entries:
    trial, refs = load_prepared_trial(args.prepared, e['member'])
    start = 10.0 if e['member'] in first_of_profile.values() else 0.0
    events, forecasts = predictor.predict_trial(trial, start_s=start)
    lo, hi = forecasts['issued_at_ms'][0], forecasts['issued_at_ms'][-1] + 100
    refs = refs[refs.original_time_ms.between(lo, hi)]
    f1 = []
    for event in LABEL_COLUMNS:
        pred = events.loc[events.event.eq(event), 'time_ms'].to_numpy()
        ref = np.sort(refs.loc[refs.event.eq(event), 'original_time_ms'].to_numpy())
        pairs, extra, missed = match_event_times(pred, ref, 50)
        f1.append(2 * len(pairs) / max(2 * len(pairs) + len(extra) + len(missed), 1))
    rows.append(dict(recording=trial.name, prosthesis=e['device_condition'], speed=e['metadata']['speed'],
                     forecasts=len(forecasts['starts']), events=len(events), macro_f1_50ms=round(float(np.mean(f1)), 3)))
    all_events.append(events)

table = pd.DataFrame(rows)
print(table.to_string(index=False))
print(f'\nMean per-recording macro F1 (+/-50 ms, illustration): {table.macro_f1_50ms.mean():.3f}')
Path(args.out).mkdir(parents=True, exist_ok=True)
table.to_csv(Path(args.out) / 'per_recording.csv', index=False)
pd.concat(all_events).to_csv(Path(args.out) / 'events.csv', index=False)
print(f'Saved {args.out}/per_recording.csv and events.csv')

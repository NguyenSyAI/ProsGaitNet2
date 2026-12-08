"""Example 4: real-time style use. Feed samples in 100-ms chunks and emit triggers as they are forecast.

Replays a recording sample by sample (as a controller would receive it), keeps a 1-s buffer, runs the model every
10 new samples and decodes triggers online. It then checks that the online triggers equal the offline
`predict_trial` result.

    python examples/04_streaming_simulation.py
"""
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference import EventDecoder, ProsGaitNetPredictor, load_prepared_trial  # noqa: E402

predictor = ProsGaitNetPredictor('pretrained_models/prosgaitnet_seed42_heldout-T02.pt', device='cpu')
calibration, _ = load_prepared_trial('data/prepared_100hz', 'data2/target_data2/imu_2026_My_pros_normal1.csv')
predictor.personalize([calibration], seconds_per_trial=90)
trial, _ = load_prepared_trial('data/prepared_100hz', 'data2/target_data2/imu_2026_My_pros_fast.csv')

buffer, decoder, online, latencies = deque(maxlen=100), EventDecoder(predictor.thresholds), [], []
n = len(trial.time_ms) - 10                       # the offline replay needs 10 future samples to score the last block
for i in range(n):
    buffer.append(trial.imu[i])                   # one new 100-Hz sample arrives
    if len(buffer) == 100 and (i - 99) % 10 == 0:  # every 100 ms once 1 s of history is available
        t0 = time.perf_counter()
        probs = predictor.forecast(predictor.standardize(np.asarray(buffer))[None])[0]
        for event, t, p in decoder.step(probs, trial.time_ms[i]):
            online.append((event, t))
        latencies.append((time.perf_counter() - t0) * 1000)

offline, _ = predictor.predict_trial(trial)
same = sorted(online) == sorted(zip(offline.event, offline.time_ms))
print(f'{trial.name}: {len(online)} online triggers; identical to offline replay: {same}')
print(f'model + decoding time per 100-ms step on CPU: median {np.median(latencies):.2f} ms, '
      f'95th percentile {np.percentile(latencies, 95):.2f} ms')
print('first triggers:', online[:6])

# Inference

Use a trained ProsGaitNet model to forecast gait events in new recordings. The inference path reproduces the
publication pipeline exactly. It was tested against the notebooks: identical resampling, BatchNorm statistics
within 3 × 10⁻⁶, probabilities within 3 × 10⁻⁵, and identical triggers (7,119 of 7,119).

## 1. Input format

A CSV per recording (the study format):

| Column | Unit / meaning |
|---|---|
| `Time` | timestamp in ms (irregular sampling is fine) |
| `acc_x5, acc_y5, acc_z5, norm_acc5, gyro_x5, gyro_y5, gyro_z5, norm_gyro5` | shank IMU (sensor 5): acceleration in g, angular velocity in deg/s (see [dataset.md](dataset.md#2-raw-csv-format)) |
| `acc_x4, acc_y4, acc_z4, norm_acc4, gyro_x4, gyro_y4, gyro_z4, norm_gyro4` | foot IMU (sensor 4): same units |

Other columns are ignored. Labels are not needed. Sensors, placement and units must match the study's.

Processing applied automatically:

1. Resampling to 100 Hz (linear) and recomputation of both magnitudes.
2. Standardization with the source-training scaler stored in the model file.
3. One forecast every 100 ms from the last 1 s.
4. Skipping of windows that span a sampling gap > 30 ms.

## 2. Model loading

```python
from src.models import load_model

model, meta = load_model('pretrained_models/prosgaitnet_seed42_heldout-T02.pt')   # release file
model, meta = load_model('checkpoints/prosgaitnet/seed_42/held_out_T02/best.pt')   # training checkpoint
model, meta = load_model('results/common/.../setup_090s/personalized.pt')          # personalized snapshot

meta['architecture'], meta['population_bn'], meta['thresholds']
# 'cnn_gru_attention', True, {'HS': 0.5, 'P1': 0.5, 'P2': 0.3, 'P3': 0.3, 'P4': 0.45, 'TO': 0.45}
```

`load_model` detects the format, the architecture and the adaptation modules from the weights. Models with
population BatchNorm are set to use the **target** statistics, as in the paper.

The model call is `model(x, domain)`:

- `x` is a float32 tensor `[batch, 100, 16]` (standardized).
- `domain` is `'target'` for adapted models.
- It returns `{'event_logits': [batch, 10, 6], 'features': [batch, 32]}`.

## 3. Single-trial prediction

```bash
python scripts/inference.py --model pretrained_models/prosgaitnet_seed42_heldout-T02.pt \
    --input recording.csv --calibrate calibration_walk.csv --calibrate-seconds 90 --out outputs/ --plot
```

```python
from src.inference import ProsGaitNetPredictor, read_trial_csv

predictor = ProsGaitNetPredictor('pretrained_models/prosgaitnet_seed42_heldout-T02.pt', device='cpu')
predictor.personalize([read_trial_csv('calibration_walk.csv')], seconds_per_trial=90)   # recommended
events, forecasts = predictor.predict_trial(read_trial_csv('recording.csv'))
print(events.head())
```

**Personalization** (`--calibrate`) re-estimates the target BatchNorm statistics from unlabeled walking of the
*same user with the same prosthesis*. It uses gap-free, non-overlapping 1-s windows from the start of each
calibration file; at least 2 windows are required. In the paper:

- 90 s pooled across all prosthesis-speed conditions raised F1 from 0.859 to 0.887.
- A single 10-s walk helped on the same prosthesis (+6.5 points at the same speed, +5.6 at other speeds).
- On a different prosthesis it hurt (−2.8 to −3.8 points).

Personalize again whenever the prosthesis changes.

## 4. Batch prediction

```bash
# every CSV in a folder (recursively), with plots and raw forecast probabilities
python scripts/inference.py --model pretrained_models/prosgaitnet_seed42_heldout-T02.pt \
    --input recordings/ --calibrate calib/user01_*.csv --calibrate-seconds 10 \
    --out outputs/ --plot --save-forecasts
```

Several `--input` items (files, folders, glob patterns) can be mixed. Each trial gets `<trial>_events.csv`, and
all trials are combined into `outputs/events.csv`. See `examples/02_batch_prediction.py` for the Python version.

## 5. Streaming (real-time) use

```python
from src.inference import EventDecoder

decoder = EventDecoder(predictor.thresholds)
# every 10 new samples at 100 Hz (i.e., every 100 ms):
x = predictor.standardize(last_100_samples)[None]            # [1, 100, 16]
probs = predictor.forecast(x)[0]                             # [10, 6], rows = +10 ... +100 ms
for event, time_ms, p in decoder.step(probs, t_last_sample_ms):
    trigger(event, time_ms)                                  # predicted event time (ms)
# call decoder.reset() after a gap or when a new recording starts
```

`examples/04_streaming_simulation.py` replays a CSV this way and checks that it matches the offline result.

## 6. Output explanation

`<trial>_events.csv`, one row per predicted event:

| Column | Meaning |
|---|---|
| `trial` | input file name |
| `event` | HS, P1, P2, P3, P4 or TO |
| `time_ms` | predicted event time, on the input's time axis (ms) |
| `probability` | model score at that time (≥ the event's threshold) |
| `issued_at_ms` | time of the last input sample when the forecast was issued |
| `lead_ms` | `time_ms − issued_at_ms` (10–100 ms): how far ahead the event was forecast |

`<trial>_forecasts.npz` (with `--save-forecasts`):

| Array | Meaning |
|---|---|
| `starts` | first input sample of each 1-s window on the 100-Hz grid |
| `issued_at_ms` | issue times |
| `probabilities` | `[N, 10, 6]`: P(event k at issue time + 10·(h+1) ms) |

`<trial>_plot.png` (with `--plot`) shows a 5-s window: angular velocity, forecast probabilities, and triggers.

![Example output](../figures/example_inference.png)

## 7. Caveats

- **Filtering.** The model inputs must be low-pass filtered exactly like the training data (zero-phase 4th-order Butterworth, 4.25 Hz; offline only). For raw data from another sensor system, or for real-time use, use [deployment_kit/](../deployment_kit/) (`calibrate_new_sensor.py`, `--mode realtime`).

- The models were trained on three male right-side transtibial users walking steadily on a treadmill.
  Generalization to other users, terrains, transitions or sensor setups is untested.
- The paper's evaluation is an offline causal replay. Acquisition, computation and actuation latency were not
  measured, so the usable lead on a device may be shorter than `lead_ms`.
- Thresholds of label-free models were selected on unimpaired validation data.

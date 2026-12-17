# ProsGaitNet Deployment Kit

Self-contained folder for running ProsGaitNet gait-event forecasting on another system that has one IMU on the
**shank** and one on the **foot**. **Read `instruction.pdf` first.** It specifies the input (channels, axes, units,
ranges, filter), the gait-event signal patterns, the three models, the output, and how to calibrate a new sensor
system. Every number in it was measured from the study data or by running the code in this folder.

## Contents

| File | Purpose |
|---|---|
| `instruction.pdf` / `instruction.tex` | full instructions (12 pages) |
| `prosgaitnet_infer.py` | stand-alone inference: model, personalization, forecasting, event decoding |
| `calibrate_new_sensor.py` | converts raw recordings of a different IMU system into the model's input format |
| `reference_templates.npz` | training-data average gait cycles and channel ranges (used by the calibration tool) |
| `models/` | 3 pretrained models; use `prosgaitnet_seed42_heldout-T02.pt`. All nine models of the paper are in [`../pretrained_models/`](../pretrained_models/) (same format; `prosgaitnet_infer.py` loads them) |
| `examples/` | study-format recordings, a simulated "new system" export, and expected outputs |
| `figures/` | figures used in the instructions |

## Install

```bash
pip install -r requirements.txt        # numpy, pandas, scipy, torch, matplotlib
```

## Run

```bash
# A) data already in the study format (16 channels, g, deg/s, study axes and filter)
python prosgaitnet_infer.py --model models/prosgaitnet_seed42_heldout-T02.pt \
    --calibrate examples/T02_proflex_normal_90s_calibration_walk.csv --calibrate-seconds 90 \
    --input examples/T02_proflex_slow_60s.csv --output events.csv

# B) data from a NEW IMU system (raw signals): calibrate once, convert, run
python calibrate_new_sensor.py fit --input examples/new_system_walk_90s.csv \
    --time-column timestamp_s --time-scale 1000 \
    --foot-acc foot_AccX_ms2 foot_AccY_ms2 foot_AccZ_ms2 --foot-gyro foot_GyrX_rads foot_GyrY_rads foot_GyrZ_rads \
    --shank-acc shank_AccX_ms2 shank_AccY_ms2 shank_AccZ_ms2 --shank-gyro shank_GyrX_rads shank_GyrY_rads shank_GyrZ_rads \
    --out calibration.json --report calibration_report.png
python calibrate_new_sensor.py apply --calibration calibration.json --input examples/new_system_walk_90s.csv --out walk.csv
python calibrate_new_sensor.py apply --calibration calibration.json --input examples/new_system_trial_60s.csv --out trial.csv
python prosgaitnet_infer.py --model models/prosgaitnet_seed42_heldout-T02.pt \
    --calibrate walk.csv --calibrate-seconds 90 --input trial.csv --output events.csv
```

Both runs give about 53 events of each type in 60 s; compare with `examples/expected_output/`.

## Five things to know

1. **Input:** 16 channels: shank IMU (sensor 5) then foot IMU (sensor 4). Each sensor gives acc x/y/z, |acc|,
   gyro x/y/z, |gyro|, in **g** and **deg/s**, at 100 Hz. Foot: +z up (normal to the instep), +y along the ankle
   axis, **+x toward the toes**. Shank: **+x down the shank**, z out of the skin; the sensor is rotated about the
   shank axis (on the calf).
2. **The training signals were low-pass filtered with a zero-phase (forward-backward) 4th-order Butterworth at
   4.25 Hz.** This is offline only. For real time, use `--mode realtime` (causal 6 Hz) plus
   `prosgaitnet_infer.py --time-shift-ms 38`. Accuracy drops only slightly, but forecast lead falls from ~50-60 ms
   to ~10-20 ms (instruction.pdf, Section 8).
   **Simplest example:** `python predict_p2.py --input <csv> --threshold 0.3` prints "P2 will happen in X ms";
   its `predict_once(model, last_1s)` is the function to call in a live loop.
   **Only some events needed?** Add `--events HS P2` (any subset of HS P1 P2 P3 P4 TO). The model still
   forecasts all six, but each event is decoded independently, so the kept events are identical to a full run.
3. **A different sensor system must be calibrated** with `calibrate_new_sensor.py`. It handles units, axes, the
   gyro sign, sampling rate, the ±2 g clipping of the original hardware, and the filter.
4. **Personalize** each user with ~90 s of unlabeled walking with the prosthesis in use (mixed speeds). Repeat it
   when the prosthesis changes.
5. **Output:** one row per predicted event (HS, P1, P2, P3, P4, TO) with `time_ms`, `probability`, `issued_at_ms`
   and `lead_ms` (10-100 ms ahead).

License: code MIT; models and data CC BY 4.0. Cite the ProsGaitNet paper (see the main repository).

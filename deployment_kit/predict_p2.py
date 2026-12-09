"""Simple example: print "P2 will happen in X ms" while replaying a recording as if it were live.

Every --every-ms, the last 1 s of IMU data is given to the model. If the P2 probability in the next
100 ms passes --threshold, the script prints when P2 is expected.

Examples
  python predict_p2.py --input examples/T02_proflex_slow_60s.csv
  python predict_p2.py --input examples/T02_proflex_slow_60s.csv --threshold 0.4
  python predict_p2.py --input my_trial.csv --calibrate my_walk_90s.csv --event HS

Input CSV: study format (Time in ms + the 16 channels; see instruction.pdf). For a different sensor
system, run calibrate_new_sensor.py apply first.

For a real system, call predict_once(model, last_1s) yourself whenever new data arrives;
last_1s = the newest 100 samples at 100 Hz, shape (100, 16), same column order as the CSV.
"""
import argparse

import numpy as np

from prosgaitnet_infer import (EVENTS, HISTORY, REFRACTORY_MS, _crosses_gap, calibration_windows,
                               forecast, load_model, personalize, read_csv, standardize)


def predict_once(model, last_1s, event="P2"):
    """One forecast from the newest 1 s (100 x 16, raw units).

    Returns (time_until_event_ms, probability): the most likely time of `event` within the next
    10..100 ms and the model's probability for it. Compare the probability with your threshold.
    """
    probs = forecast(model, standardize(np.asarray(last_1s, np.float32)[None]))[0]   # (10, 6)
    column = probs[:, EVENTS.index(event)]                                             # 10 future steps
    step = int(column.argmax())
    return 10 * (step + 1), float(column[step])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/prosgaitnet_seed42_heldout-T02.pt")
    ap.add_argument("--input", required=True, help="recording CSV to replay")
    ap.add_argument("--event", default="P2", choices=EVENTS)
    ap.add_argument("--threshold", type=float, default=None,
                    help="probability needed to report the event (default: the model's tuned value, P2 = 0.30)")
    ap.add_argument("--calibrate", help="optional ~90 s unlabeled walk of the same user (personalization)")
    ap.add_argument("--every-ms", type=int, default=100,
                    help="how often to run the model (100 = as in the paper; smaller = earlier warnings, untested)")
    ap.add_argument("--show-all", action="store_true", help="also print forecasts below the threshold")
    a = ap.parse_args()

    model, tuned = load_model(a.model)
    threshold = tuned[a.event] if a.threshold is None else a.threshold
    if a.calibrate:
        personalize(model, calibration_windows(*read_csv(a.calibrate)))
    print(f"event={a.event}  threshold={threshold}  model runs every {a.every_ms} ms")

    grid, imu, gaps = read_csv(a.input)          # resampled to 100 Hz (grid in ms)
    every = max(1, a.every_ms // 10)
    last_event_time = -np.inf
    for end in range(HISTORY, len(grid) + 1, every):        # `end` = newest sample index + 1
        now = grid[end - 1]
        if _crosses_gap(gaps, grid[end - HISTORY], now):     # skip windows containing a data gap
            continue
        in_ms, p = predict_once(model, imu[end - HISTORY:end], a.event)
        event_time = now + in_ms
        if p >= threshold and event_time - last_event_time >= REFRACTORY_MS:
            last_event_time = event_time
            print(f"t = {now:8.0f} ms: {a.event} will happen in {in_ms:3d} ms "
                  f"(at {event_time:.0f} ms, p = {p:.2f})")
        elif a.show_all:
            print(f"t = {now:8.0f} ms:   (best guess {in_ms:3d} ms, p = {p:.2f} < {threshold})")


if __name__ == "__main__":
    main()

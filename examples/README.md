# Examples

Run from the repository root after downloading `data/prepared_100hz` (`python scripts/download_data.py`).

| Script | Shows |
|---|---|
| `01_single_trial_prediction.py` | personalize a released model on 90 s of a user's walking, forecast one recording, compare with annotations, plot |
| `02_batch_prediction.py` | the paper's 9 × 10-s personalization protocol and batch prediction for all recordings of a user |
| `03_load_and_inspect_model.py` | load any checkpoint format, print metadata and parameter counts, run a forward pass |
| `04_streaming_simulation.py` | sample-by-sample (real-time style) inference with an online decoder; checks equality with the offline result and reports per-step latency |

```bash
python examples/01_single_trial_prediction.py
python examples/02_batch_prediction.py --user target_data2
python examples/03_load_and_inspect_model.py pretrained_models/prosgaitnet_seed42_heldout-T02.pt
python examples/04_streaming_simulation.py
```

The F1 values printed by examples 1 and 2 are illustrations on individual recordings. The paper's metrics come
from `scripts/evaluate.py` (fixed scoring windows, annotation quality control, cohort averaging).

Use your own recordings with `01_single_trial_prediction.py --input my_trial.csv --calibrate my_walk.csv`. The
CSV format is described in [docs/inference.md](../docs/inference.md#1-input-format).

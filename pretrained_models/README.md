# Pretrained models

## Download

The released models are small (169 KB each) and are **included directly in this folder**. No separate
download is needed: they come with `git clone`. Load them with `src.models.load_model` or
`scripts/inference.py` (examples below).

The model weights are released under the **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**
license, like the datasets they were trained on. Please cite the paper ([CITATION.cff](../CITATION.cff)) when you
use them.

## Available models

| File | Model | Seed | Held-out user | Adapted with (unlabeled) | Best epoch | Size | SHA-256 |
|---|---|---|---|---|---|---|---|
| `prosgaitnet_seed42_heldout-T02.pt` | ProsGaitNet population checkpoint (AdaBN + GRL) | 42 | T02 | T01, T03 | 29 | 169 KB | `856bfc31b6d8b3f3336c13824173f50e4435828773d77af1e4c2772816b7715b` |
| `prosgaitnet_seed52_heldout-T01.pt` | same | 52 | T01 | T02, T03 | 5 | 169 KB | `3799999feb48e2bdbc831353be15a9281d37099be17c5fd9b5b158a0d95f475c` |
| `prosgaitnet_seed52_heldout-T02.pt` | same | 52 | T02 | T01, T03 | 5 | 169 KB | `9b51214c9afa7471c7851c41b95c6d187aa488f76176bebe119407452e819402` |

Thresholds: the seed-42 file uses the paper's original `thresholds.json`. For the two seed-52 files the original threshold files were not in the available archive; they were regenerated with the same deterministic source-validation selection (scripts/evaluate.py). The F1 values reproduce the training logs.

These are the **population-adaptation checkpoints** of the paper (Run 3, run tag `v2_50ep_lr1e-4_pat_10`),
exported with `scripts/export_pretrained.py`. The paper's final ProsGaitNet result is these checkpoints after
90 s of **personalization** to the held-out user. Personalization is not stored in the file; you apply it to
each new user (see below).

Held-out performance of `prosgaitnet_seed42_heldout-T02.pt` on T02 (`--protocol common`), event macro F1:

| Personalization | ±20 ms | ±50 ms |
|---|---|---|
| none (population AdaBN) | 0.768 | 0.900 |
| 10 s | 0.758 | 0.874 |
| 90 s | 0.800 | 0.917 |

### Which model should I use?

- **For a new prosthesis user:** any of the files, personalized on the new user's own unlabeled walking (ideally
  ~90 s, with the prosthesis in use). `prosgaitnet_seed42_heldout-T02.pt` is the default in the examples. Its
  thresholds are the originals from the paper; the full evaluation pipeline was re-executed on it.
- **To reproduce a specific fold:** use the file whose held-out user matches. A model must never be evaluated on
  a user it was adapted with (e.g., do not test `…heldout-T02.pt` on T01 or T03).

### Other models from the paper

The paper's cohort results average 9 population checkpoints (seeds 42/52/100 × held-out T01/T02/T03). They also
use source-only, ablation, label-budget and horizon models. This release contains the three population
checkpoints listed above. Every other model can be retrained with the published settings using the commands in
[docs/training.md](../docs/training.md) (for example, `scripts/reproduce_paper.sh`). Any training checkpoint
(`best.pt` + `evaluation/thresholds.json`) can be converted into this release format with:

```bash
python scripts/export_pretrained.py --checkpoint checkpoints/prosgaitnet/seed_100/held_out_T01/best.pt \
    --thresholds results/main/prosgaitnet/seed_100/held_out_T01/evaluation/thresholds.json \
    --seed 100 --held-out T01 --out pretrained_models/prosgaitnet_seed100_heldout-T01.pt
```

## Input / output

| | Format |
|---|---|
| Input | `float32 [batch, 100, 16]`: 1 s at 100 Hz, channels in `feature_columns` order, standardized with `scaler_mean` / `scaler_std` from the file |
| Call | `model(x, 'target')['event_logits']` (population BatchNorm statistics) |
| Output | logits `[batch, 10, 6]`; `sigmoid` gives the probability that event *k* occurs at (last input sample + 10·(h+1) ms), h = 0…9 |
| Events | `HS, P1, P2, P3, P4, TO` |
| Decision | per 100-ms block, each event's peak probability ≥ `thresholds[event]` and ≥ 100 ms after the previous trigger of that event |

## Loading

```python
from src.models import load_model
model, meta = load_model('pretrained_models/prosgaitnet_seed42_heldout-T02.pt')

from src.inference import ProsGaitNetPredictor, read_trial_csv
predictor = ProsGaitNetPredictor('pretrained_models/prosgaitnet_seed42_heldout-T02.pt')
predictor.personalize([read_trial_csv('new_user_walk.csv')], seconds_per_trial=90)
events, forecasts = predictor.predict_trial(read_trial_csv('new_user_recording.csv'))
```

## File structure (`format = "prosgaitnet_release_v1"`)

A dictionary saved with `torch.save`:

| Key | Content |
|---|---|
| `format` | `"prosgaitnet_release_v1"` |
| `state_dict` | model weights and BatchNorm buffers (`net.*` encoder and head; `domain_head.*` training-only classifier; each BN has `source_mean/var/count` and `target_mean/var/count`) |
| `thresholds` | `{event: threshold}` selected on source validation (±20-ms F1) |
| `scaler_mean`, `scaler_std` | 16-channel input standardization (source training set) |
| `feature_columns`, `event_columns` | channel and event order |
| `sample_rate_hz`, `input_samples`, `forecast_steps` | 100, 100, 10 |
| `architecture`, `population_bn`, `gradient_reversal` | `cnn_gru_attention`, `True`, `True` |
| `training` | training configuration (lr, epochs, patience, …, seed) and `best_epoch` |
| `seed`, `held_out_user`, `adapted_with_users` | provenance |
| `source_checkpoint_sha256` | SHA-256 of the original training checkpoint |
| `description`, `paper` | text |

`load_model` also accepts training checkpoints (`best.pt`: `model_state_dict`, `config`, `epoch`, `history`,
optimizer and RNG states) and personalized snapshots (`personalized.pt`: a bare `state_dict`).

# Pretrained models

## Download

The released models are small (169 KB each) and are **included directly in this folder**. No separate
download is needed: they come with `git clone`. Load them with `src.models.load_model` or
`scripts/inference.py` (examples below).

The model weights are released under the **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**
license, like the datasets they were trained on. Please cite the paper ([CITATION.cff](../CITATION.cff)) when you
use them.

## Available models

This folder contains **all nine population-adaptation checkpoints of the paper**: three seeds (42, 52, 100) × three
leave-one-user-out folds (held-out user T01, T02, T03). Every file is a ProsGaitNet population checkpoint
(AdaBN + GRL), trained with source labels and unlabeled data from the two other prosthesis users.

| File | Seed | Held-out user | Adapted with (unlabeled) | Best epoch | Thresholds HS P1 P2 P3 P4 TO | SHA-256 |
|---|---|---|---|---|---|---|
| `prosgaitnet_seed42_heldout-T01.pt` | 42 | T01 | T02, T03 | 18 | 0.50 0.45 0.40 0.25 0.50 0.50 | `eef9bda17074fe87ebfc8f7c2274e0aa75516bbaa8c2dba76786ba40dc17fb62` |
| `prosgaitnet_seed42_heldout-T02.pt` | 42 | T02 | T01, T03 | 29 | 0.50 0.50 0.30 0.30 0.45 0.45 | `856bfc31b6d8b3f3336c13824173f50e4435828773d77af1e4c2772816b7715b` |
| `prosgaitnet_seed42_heldout-T03.pt` | 42 | T03 | T01, T02 | 8 | 0.40 0.45 0.35 0.25 0.50 0.45 | `2ae2144f12f351b8d46ee79a356124734372f0aedeed94855f0bfabceba769fb` |
| `prosgaitnet_seed52_heldout-T01.pt` | 52 | T01 | T02, T03 | 5 | 0.50 0.50 0.25 0.30 0.40 0.45 | `3799999feb48e2bdbc831353be15a9281d37099be17c5fd9b5b158a0d95f475c` |
| `prosgaitnet_seed52_heldout-T02.pt` | 52 | T02 | T01, T03 | 5 | 0.50 0.45 0.30 0.30 0.40 0.40 | `9b51214c9afa7471c7851c41b95c6d187aa488f76176bebe119407452e819402` |
| `prosgaitnet_seed52_heldout-T03.pt` | 52 | T03 | T01, T02 | 5 | 0.50 0.45 0.30 0.30 0.40 0.40 | `24a0c075e0f1c43313c297b6376d8f7f20a94c8592546cee2aa9c3b6eb71b624` |
| `prosgaitnet_seed100_heldout-T01.pt` | 100 | T01 | T02, T03 | 36 | 0.45 0.50 0.35 0.35 0.45 0.55 | `c2ae494ed8061e8650f9699f8f06e3d1fb6c51f8bf84f4457dcf261e6ee3a709` |
| `prosgaitnet_seed100_heldout-T02.pt` | 100 | T02 | T01, T03 | 11 | 0.45 0.50 0.45 0.25 0.45 0.45 | `3dea4038dd82283e01f81647d5b2fd9f676f17f7564df1f9db08af4b27118427` |
| `prosgaitnet_seed100_heldout-T03.pt` | 100 | T03 | T01, T02 | 11 | 0.50 0.50 0.40 0.25 0.40 0.45 | `330e263919ff2cc2a4b9e402ced924809b721a834355b92be8ab9f057bdce029` |

These are the **population-adaptation checkpoints** of the paper (Run 3, run tag `v2_50ep_lr1e-4_pat_10`),
exported with `scripts/export_pretrained.py`. The paper's final ProsGaitNet result is these checkpoints after
90 s of **personalization** to the held-out user. Personalization is not stored in the file; you apply it to
each new user (see below).

**Provenance (checked for every file).** The weights are the run's `best.pt` (each file's
`source_checkpoint_sha256` is the SHA-256 of that checkpoint), and the thresholds are the run's original
`evaluation/thresholds.json`, selected on source validation (±20-ms F1). All nine files share the same
architecture, input scaler, channel order and training settings (50 epochs maximum, patience 10, learning rate
1 × 10⁻⁴). They differ only in the seed and in which two users provided the unlabeled adaptation data. (An
earlier version of this folder had regenerated the seed-52 thresholds because the original files were not
available; the recovered originals are identical.)

### Held-out performance

Event macro F1 on the user the model never saw (`--protocol common`; scoring windows exclude every
personalization walk). Values are the published per-fold results of the paper (Run 9):

| File | Held-out | ±20 ms (0 / 10 / 90 s personalization) | ±50 ms (0 / 10 / 90 s personalization) |
|---|---|---|---|
| `prosgaitnet_seed42_heldout-T01.pt` | T01 | 0.725 / 0.694 / 0.706 | 0.916 / 0.914 / 0.925 |
| `prosgaitnet_seed42_heldout-T02.pt` | T02 | 0.768 / 0.758 / 0.800 | 0.900 / 0.874 / 0.917 |
| `prosgaitnet_seed42_heldout-T03.pt` | T03 | 0.575 / 0.634 / 0.636 | 0.719 / 0.802 / 0.811 |
| `prosgaitnet_seed52_heldout-T01.pt` | T01 | 0.665 / 0.679 / 0.619 | 0.890 / 0.897 / 0.909 |
| `prosgaitnet_seed52_heldout-T02.pt` | T02 | 0.731 / 0.691 / 0.759 | 0.899 / 0.826 / 0.902 |
| `prosgaitnet_seed52_heldout-T03.pt` | T03 | 0.635 / 0.687 / 0.728 | 0.835 / 0.859 / 0.880 |
| `prosgaitnet_seed100_heldout-T01.pt` | T01 | 0.731 / 0.694 / 0.711 | 0.895 / 0.901 / 0.918 |
| `prosgaitnet_seed100_heldout-T02.pt` | T02 | 0.711 / 0.634 / 0.700 | 0.868 / 0.750 / 0.862 |
| `prosgaitnet_seed100_heldout-T03.pt` | T03 | 0.591 / 0.649 / 0.679 | 0.807 / 0.824 / 0.863 |

Averaging the seeds within each user and then the three users gives Table I of the paper: F1 at ±50 ms
0.859 ± 0.062 (no personalization), 0.850 ± 0.048 (10 s) and **0.887 ± 0.033 (90 s, ProsGaitNet)**.

Re-evaluating all nine files on a CPU with `scripts/evaluate.py --protocol common` reproduces this table. Three
folds (seed 42/T02, 42/T03, 52/T01) are identical in every per-event count at ±20 and ±50 ms. In the other six,
at most two events per evaluation differ by one trigger (GPU vs CPU rounding at a threshold; macro F1 changes by
≤ 1.4 × 10⁻⁴).

### Which model should I use?

- **For a new prosthesis user:** any of the files, personalized on the new user's own unlabeled walking (ideally
  ~90 s, with the prosthesis in use). `prosgaitnet_seed42_heldout-T02.pt` is the default in the examples and in
  the deployment kit. The rows of the table above are scored on different held-out users (three rows per user), so
  they are not a ranking of the files. Averaging the predictions of several files was **not** evaluated.
- **To reproduce a specific fold:** use the file whose held-out user matches. A model must never be evaluated on
  a user it was adapted with (e.g., do not test `…heldout-T02.pt` on T01 or T03).
- **To reproduce the cohort results:** evaluate all nine files on their held-out users and average as above.

### Other models from the paper

The paper also uses source-only, ablation (AdaBN only, GRL only, CNN, CNN + GRU), label-budget and horizon
models. They are not part of this release. Every one of them can be retrained with the published settings
using the commands in [docs/training.md](../docs/training.md) (for example, `scripts/reproduce_paper.sh`). A
population training checkpoint (`best.pt` + `evaluation/thresholds.json`) can be converted into this release
format with:

```bash
python scripts/export_pretrained.py --checkpoint checkpoints/prosgaitnet/seed_100/held_out_T01/best.pt \
    --thresholds results/main/prosgaitnet/seed_100/held_out_T01/evaluation/thresholds.json \
    --seed 100 --held-out T01 --out my_models/prosgaitnet_seed100_heldout-T01_retrained.pt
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

The stand-alone loader of the deployment kit (`deployment_kit/prosgaitnet_infer.py`) reads the same files and
gives identical probabilities for all nine.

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

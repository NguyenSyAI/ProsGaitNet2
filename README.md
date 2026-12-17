# ProsGaitNet2

### Unsupervised Domain Adaptation and Personalization for IMU-Based Gait-Event Forecasting in Prosthesis Users

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](#license)
[![Data and models: CC BY 4.0](https://img.shields.io/badge/data%20%26%20models-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Reproducible](https://img.shields.io/badge/results-reproduced-brightgreen.svg)](docs/reproducibility.md)

Official code for the paper

> **ProsGaitNet: Unsupervised Domain Adaptation and Personalization for IMU-Based Gait Event Forecasting in Prosthesis Users**
> Sy Nguyen, Md Sanzid Bin Hossain, and Hwan Choi
> *IEEE Journal of Biomedical and Health Informatics* (under review, 2026)

ProsGaitNet forecasts **when six gait events will occur in the next 100 ms** from 1 s of foot- and shank-mounted IMU data. It is trained on labeled **unimpaired** gait and transferred to **prosthesis users without any of their labels**.

---

## Contents

- [Overview](#overview)
- [Method](#method)
- [Datasets](#datasets)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Results](#results)
- [Pretrained models](#pretrained-models)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository structure](#repository-structure)
- [Citation](#citation)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Overview

<p align="center">
  <a href="figures/fig1_overview.png"><img src="figures/fig1_overview.png" width="85%" alt="ProsGaitNet overview"></a>
</p>

Models trained on unimpaired gait miss many events when applied to prosthetic gait, and annotating prosthesis-user data is expensive. ProsGaitNet closes most of this gap **without target labels**:

| Stage | What it uses | What it changes |
|---|---|---|
| **1. Source pretraining** | Labeled unimpaired walking (9 participants) | All weights |
| **2. Population adaptation** | *Unlabeled* walking of other prosthesis users | Weights + target-population BatchNorm statistics (AdaBN) + adversarial alignment (gradient reversal, GRL) |
| **3. Personalization** | ~90 s of the new user's *unlabeled* walking | Only the BatchNorm statistics (weights fixed) |

**Key findings (leave-one-user-out, 3 prosthesis users, F1 at ±50 ms):**

- Source-only transfer: **0.700**. Population adaptation (AdaBN + GRL): **0.859**. Plus 90-s personalization: **0.887**.
- That nearly matches fully supervised training with all labels from the other prosthesis users (**0.889**), with no target labels at all.
- Personalization transfers across **walking speeds** but not reliably across **prostheses**, so it should be repeated with the prosthesis in use.

> **Note on terminology.** The adaptation is *unsupervised*: target-population AdaBN plus a DANN-style gradient reversal layer, followed by AdaBN personalization. Discrepancy losses such as Deep CORAL, MMD or JMMD are **not** used. The optional "JS + AdaBN + GRL" configuration (RQ4) additionally uses labels from the other prosthesis users, making it semi-supervised.

## Method

<p align="center">
  <a href="figures/fig4_methods_overview.png"><img src="figures/fig4_methods_overview.png" width="95%" alt="Model and evaluation protocol"></a>
</p>

- **Input:** 1 s of 16 IMU channels at 100 Hz: shank (sensor 5) and foot (sensor 4) IMUs, each with 3-axis acceleration (g), acceleration magnitude, 3-axis angular velocity (deg/s) and angular-velocity magnitude.
- **Encoder:** multiscale 1-D CNN (stem 24×3; parallel kernels 3/5/7 × 16), then two dilated residual blocks (dilation 1, 2; 32 channels), then a unidirectional GRU (32), then temporal attention pooling (32→64→1).
- **Output:** 60 logits = 10 future samples (10–100 ms) × 6 events: heel strike **HS**, maximum downward acceleration **P1**, foot-flat **P2**, heel rise **P3**, maximum upward acceleration **P4**, toe-off **TO**.
- **Adaptation:** domain-specific BatchNorm (shared γ/β, separate source/target running statistics) and a 2-class domain classifier behind a gradient reversal layer (λ = 0.10).
- **Decoding:** within each 100-ms block, take each event's peak; emit a trigger if it exceeds the event's threshold and is ≥100 ms after the previous trigger of that event.
- **Size:** 33,397 parameters at inference (+1,122 for the training-only domain classifier).

See [docs/training.md](docs/training.md) for the losses and optimization details.

## Datasets

<p align="center">
  <a href="figures/fig2_imu_placement_and_events.png"><img src="figures/fig2_imu_placement_and_events.png" width="45%" alt="IMU placement and gait events"></a>
  <a href="figures/fig3_prostheses.png"><img src="figures/fig3_prostheses.png" width="38%" alt="Prostheses"></a>
</p>

| Dataset | Participants | Conditions | Recordings | Duration |
|---|---|---|---|---|
| `soft_label_healthy_dataset` (source) | 9 unimpaired (S01–S03, S05–S10) | slow / normal / fast treadmill walking | 26 CSV (S06 has no fast trial) | 79.0 min |
| `prosthesis_dataset` (target) | 3 transtibial prosthesis users (T01–T03) | 3 prostheses × 3 speeds | 28 CSV (+1 marked `_nouse`, excluded) | 80.4 min |

Prostheses: **P1** the participant's own prosthesis, **P2** Össur Pro-Flex Pivot, **P3** PHHP pneumatic-hydraulic prototype (100 kPa).

The data are **not stored in this repository**. They are distributed through Google Drive (see [data/dataset_download.md](data/dataset_download.md)). The processing pipeline, the per-participant file table and the format of `prepared_100hz` are documented in [docs/dataset.md](docs/dataset.md).

<p align="center"><a href="figures/data_pipeline.png"><img src="figures/data_pipeline.png" width="95%" alt="Data pipeline"></a></p>

## Installation

```bash
git clone https://github.com/NguyenSyAI/ProsGaitNet2.git
cd ProsGaitNet2
conda env create -f environment.yml        # or: python -m venv .venv && pip install -r requirements.txt
conda activate prosgaitnet2
python -m pytest tests -q                  # model and pipeline tests (data-dependent tests skip if data are absent)
```

Details, including GPU builds of PyTorch, are in [docs/installation.md](docs/installation.md).

## Quick start

```bash
# 1. Get the prepared data (about 65 MB) from Google Drive and verify its fingerprints
python scripts/download_data.py

# 2. Forecast gait events on a recording with a pretrained model, personalized on 90 s of the same user
python scripts/inference.py --model pretrained_models/prosgaitnet_seed42_heldout-T02.pt \
    --input my_recording.csv --calibrate my_calibration_walk.csv --calibrate-seconds 90 --out outputs/ --plot
```

<p align="center"><a href="figures/example_inference.png"><img src="figures/example_inference.png" width="80%" alt="Example prediction"></a></p>

## Training

```bash
# Source pretraining on unimpaired gait (one model per seed)
python scripts/train.py --config configs/source_pretrain.yaml --seeds 42 52 100

# Population adaptation (AdaBN + GRL) for every leave-one-user-out fold
python scripts/train.py --config configs/prosgaitnet.yaml --seeds 42 52 100 --held-out all

# Semi-supervised variant (JS + AdaBN + GRL) with 10 % of the other users' labels
python scripts/train.py --config configs/label_budget.yaml --arm joint_population --budget 10 --held-out all
```

Fine-tuning, resuming, multi-GPU execution and all hyperparameters are covered in [docs/training.md](docs/training.md).

## Evaluation

```bash
# Table I protocol: held-out user, 0 / 10 / 90 s personalization, F1 at ±20 and ±50 ms
python scripts/evaluate.py --config configs/prosgaitnet.yaml --protocol common --seeds 42 52 100 --held-out all
python scripts/summarize.py --results results/common
```

Cross-subject, cross-domain (speed and prosthesis transfer), and forecast-horizon evaluation are covered in [docs/evaluation.md](docs/evaluation.md).

## Inference

**Deploying on another foot + shank IMU system?** Use the self-contained [deployment_kit/](deployment_kit/). It includes [instruction.pdf](deployment_kit/instruction.pdf) (input specification, axes, ranges, signal patterns, real-time use) and a calibration tool for new sensors.

[docs/inference.md](docs/inference.md) covers single-trial and batch prediction, real-time streaming, model loading, and the output format. Runnable examples are in [examples/](examples/).

## Results

Held-out performance, mean ± SD across the three held-out users (3 seeds each). Scoring windows exclude every personalization walk. Every value below was re-derived from the saved result files ([docs/results.md](docs/results.md)).

| Configuration | Target labels | Personalization | Precision | Recall | **F1 (±50 ms)** | MAE (ms) | Avg. F1 (±10–100 ms) |
|---|---|---|---|---|---|---|---|
| Source only | 0 % | – | 0.962 | 0.601 | 0.700 ± 0.070 | 14.2 | 0.651 |
| AdaBN | 0 % | – | 0.935 | 0.655 | 0.745 ± 0.067 | 13.3 | 0.698 |
| GRL | 0 % | – | 0.969 | 0.805 | 0.871 ± 0.049 | 13.9 | 0.814 |
| AdaBN + GRL | 0 % | – | 0.945 | 0.799 | 0.859 ± 0.062 | 13.9 | 0.806 |
| AdaBN + GRL | 0 % | 10 s | 0.939 | 0.791 | 0.850 ± 0.048 | 13.7 | 0.799 |
| **ProsGaitNet** (AdaBN + GRL) | **0 %** | **90 s** | 0.944 | 0.844 | **0.887 ± 0.033** | 13.8 | **0.833** |
| Target only | 100 % | – | 0.937 | 0.758 | 0.827 ± 0.095 | 12.6 | 0.783 |
| Joint supervised (JS) | 100 % | – | 0.979 | 0.836 | 0.889 ± 0.039 | 11.4 | 0.843 |
| JS + AdaBN + GRL | 100 % | 90 s | 0.964 | 0.858 | 0.902 ± 0.032 | 11.5 | 0.857 |

<p align="center">
  <a href="figures/fig5_paired_contrasts.png"><img src="figures/fig5_paired_contrasts.png" width="95%" alt="Paired contrasts"></a>
</p>

| Personalization transfer (Fig. 6) | Tolerance sensitivity (Fig. 7) | Forecast horizon (Fig. 8) |
|---|---|---|
| [<img src="figures/fig6_personalization_transfer.png" width="300">](figures/fig6_personalization_transfer.png) | [<img src="figures/fig7_tolerance_sensitivity.png" width="260">](figures/fig7_tolerance_sensitivity.png) | [<img src="figures/fig8_forecast_horizon.png" width="260">](figures/fig8_forecast_horizon.png) |

Encoder ablation (AdaBN + GRL, F1 at ±50 ms): CNN 0.798, CNN + GRU 0.853, **CNN + GRU + attention 0.858**.
Forecast horizon (10–100-ms lead band, with personalization): 100 ms 0.888, 200 ms 0.872, 300 ms 0.855, 500 ms 0.738.

## Pretrained models

All nine ProsGaitNet population checkpoints of the paper (AdaBN + GRL; seeds 42, 52, 100 × held-out users T01, T02, T03) are included in [pretrained_models/](pretrained_models/):

| Held-out user | Adapted with (unlabeled) | Files |
|---|---|---|
| T01 | T02, T03 | `prosgaitnet_seed42_heldout-T01.pt`, `prosgaitnet_seed52_heldout-T01.pt`, `prosgaitnet_seed100_heldout-T01.pt` |
| T02 | T01, T03 | `prosgaitnet_seed42_heldout-T02.pt` (default in the examples), `prosgaitnet_seed52_heldout-T02.pt`, `prosgaitnet_seed100_heldout-T02.pt` |
| T03 | T01, T02 | `prosgaitnet_seed42_heldout-T03.pt`, `prosgaitnet_seed52_heldout-T03.pt`, `prosgaitnet_seed100_heldout-T03.pt` |

Each file contains the weights, the paper's original per-event thresholds, the input scaler and provenance metadata (169 KB). Evaluated on their held-out users, the nine files reproduce the paper's per-fold results, apart from one-trigger CPU/GPU rounding differences in some folds. **Personalize** a model to each new user before use. Checksums, per-fold scores and the file format are described in [pretrained_models/README.md](pretrained_models/README.md).

## Reproducing the paper

The full sequence is in [scripts/reproduce_paper.sh](scripts/reproduce_paper.sh) and [docs/reproducibility.md](docs/reproducibility.md):

1. `download_data.py`, or `prepare_data.py` from the raw CSVs (verified to reproduce the published fingerprints).
2. Source pretraining (3 seeds).
3. Population adaptation: AdaBN + GRL, AdaBN only, GRL only (3 seeds × 3 folds each).
4. Encoder ablations (CNN, CNN + GRU).
5. Label-budget arms (target only, JS, JS + AdaBN + GRL × 10/50/100 %).
6. Horizon models (200/300/500 ms).
7. Evaluation (`main`, `common` with 0/10/90-s personalization, `transfer`, `horizon`).
8. `summarize.py` to produce cohort tables.

The repository code reuses the publication notebooks' functions **verbatim**. It was checked against the published outputs:

- Rebuilding the data from raw CSVs gives identical fingerprints.
- Re-evaluating a released checkpoint gives identical thresholds and per-event tables.
- Personalization reproduces the published F1 (0.8997 → 0.9172) and BN statistics (within 3 × 10⁻⁶).
- One training epoch of each trainer produces weights bit-identical to the notebook code.

## Repository structure

```
ProsGaitNet2/
├── README.md  LICENSE  CITATION.cff  CITATION.bib  requirements.txt  environment.yml  pytest.ini  .gitignore
├── configs/              experiment YAML files (one per paper configuration)
├── data/                 dataset README, Google Drive links, file manifest (no data in git)
├── pretrained_models/    released models + README
├── checkpoints/          training outputs (git-ignored) + README
├── src/
│   ├── datasets/         raw → prepared_100hz, splits, windows, label budgets, personalization prefixes
│   ├── models/           ProsGaitNet, domain-specific BN, gradient reversal, checkpoint loading
│   ├── losses/           event BCE, domain-adversarial loss
│   ├── training/         source pretraining, population adaptation, label budgets, horizons
│   ├── evaluation/       decoding, matching, metrics, personalization, transfer, horizon, aggregation
│   ├── inference/        raw-CSV predictor for deployment
│   ├── visualization/    plots
│   └── utils/            constants, config, ids, I/O, seeding
├── scripts/              train, evaluate, inference, download/prepare data, summarize, export, launch_grid
├── examples/             runnable inference examples
├── tests/                unit and reproduction tests
├── figures/              paper figures and data-pipeline diagram
└── docs/                 installation, dataset, training, evaluation, inference, reproducibility, results
```

## Citation

```bibtex
@article{nguyen2026prosgaitnet,
  title   = {ProsGaitNet: Unsupervised Domain Adaptation and Personalization for {IMU}-Based Gait Event Forecasting in Prosthesis Users},
  author  = {Nguyen, Sy and Hossain, Md Sanzid Bin and Choi, Hwan},
  journal = {IEEE Journal of Biomedical and Health Informatics},
  year    = {2026},
  note    = {Under review}
}
```

GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff). The volume, pages and DOI will be added after publication.

## License

| Component | License |
|---|---|
| Source code (`src/`, `scripts/`, `examples/`, `tests/`) | [MIT License](LICENSE) |
| Datasets (Google Drive) and pretrained model weights (`pretrained_models/`) | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) |

When you use the data or models, please cite the paper ([Citation](#citation)).

## Acknowledgements

This work was supported by the National Science Foundation under FRR 2246671 and by the National Institute on Disability, Independent Living, and Rehabilitation Research (NIDILRR grant number 90REGE0032). NIDILRR is a Center within the Administration for Community Living (ACL), Department of Health and Human Services (HHS). The contents do not necessarily represent the policy of NIDILRR, ACL, or HHS, and you should not assume endorsement by the Federal Government. All experimental procedures were approved by the University of Central Florida Institutional Review Board (STUDY00008402).

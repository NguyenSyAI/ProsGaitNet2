# Training

All training goes through `scripts/train.py`, driven by a YAML file in `configs/`. Every experiment in the paper
has its own config. Outputs go to `checkpoints/<experiment>/seed_<s>/{source_pretrain | held_out_<T0x>}/`.

```
checkpoints/prosgaitnet/seed_42/
├── source_pretrain/            best.pt  last.pt  history.json  run_contract.json  training_complete.json
├── held_out_T01/               (population adaptation with T02 and T03 unlabeled)
├── held_out_T02/
└── held_out_T03/
```

## 1. Training from scratch

The paper's pipeline has two training stages per seed:

```bash
# Stage 1: source pretraining on labeled unimpaired gait (21 recordings; validation on 5)
python scripts/train.py --config configs/source_pretrain.yaml --seeds 42 52 100

# Stage 2: population adaptation for each leave-one-user-out fold (initialized from stage 1)
python scripts/train.py --config configs/prosgaitnet.yaml --seeds 42 52 100 --held-out all
```

Stage 2 is ProsGaitNet's "AdaBN + GRL". The third stage, **personalization**, is not training: it re-estimates
BatchNorm statistics at evaluation or deployment time (see [evaluation.md](evaluation.md) and
[inference.md](inference.md)).

### All configurations in the paper

| Paper name | Command |
|---|---|
| Source only (RQ1) | `train.py --config configs/source_pretrain.yaml` |
| AdaBN + GRL (RQ2, ProsGaitNet) | `train.py --config configs/prosgaitnet.yaml --held-out all` |
| AdaBN only (RQ2) | `train.py --config configs/ablation_adabn_only.yaml --held-out all` |
| GRL only (RQ2) | `train.py --config configs/ablation_grl_only.yaml --held-out all` |
| Encoder: CNN (Table II) | `train.py --config configs/ablation_cnn.yaml --stage source_pretrain`, then `train.py --config configs/ablation_cnn.yaml --held-out all` |
| Encoder: CNN + GRU (Table II) | same with `configs/ablation_cnn_gru.yaml` |
| Target only, b % labels (RQ4) | `train.py --config configs/label_budget.yaml --arm target_only --budget b --held-out all` |
| JS, b % labels (RQ4) | `train.py --config configs/label_budget.yaml --arm joint_supervised --budget b --held-out all` |
| JS + AdaBN + GRL, b % labels (RQ4, semi-supervised) | `train.py --config configs/label_budget.yaml --arm joint_population --budget b --held-out all` |
| 200 / 300 / 500-ms horizon | `train.py --config configs/horizon_300ms.yaml --stage horizon_source`, then `train.py --config configs/horizon_300ms.yaml --held-out all` |

Here b ∈ {10, 50, 100}. The ablations and label-budget arms reuse the source checkpoint of `prosgaitnet`
(`source_experiment: prosgaitnet` in their configs), exactly as in the paper. The target-only arm starts from
random weights.

## 2. Fine-tuning

"Fine-tuning" in this project means continuing training from an existing checkpoint with new data:

```bash
# Population adaptation from any source checkpoint (e.g., one you trained elsewhere)
python scripts/train.py --config configs/prosgaitnet.yaml --held-out T01 --init path/to/source/best.pt

# Joint supervised fine-tuning with labeled prosthesis data, from a source checkpoint
python scripts/train.py --config configs/label_budget.yaml --arm joint_supervised --budget 100 \
    --held-out T01 --init checkpoints/prosgaitnet/seed_42/source_pretrain/best.pt
```

To adapt a released model to a **new prosthesis user without labels**, do not train. Personalize it instead
(`scripts/inference.py --calibrate …`), which re-estimates BatchNorm statistics in seconds.

> To adapt with your own unlabeled prosthesis recordings, convert them to the `prepared_100hz` format
> (`scripts/prepare_data.py` reads the study CSV format) and add them as target recordings. The split logic in
> `src/datasets/splits.py` expects the three study users and checks the published counts, so extend
> `prepare_publication_data` for new cohorts (assumption: this extension is not part of the published code).

## 3. Resuming training

Training resumes automatically. Each epoch writes `last.pt` with the model, the optimizer, all RNG states
(Python, NumPy, Torch, CUDA and both data-loader generators) and the history. Re-running the **same command**
continues after the last finished epoch. The result is identical to an uninterrupted run on the same hardware.

- A finished fit (`training_complete.json` present) is skipped.
- `run_contract.json` stores the config, data fingerprints, dataset sizes and the initialization's SHA-256. If any
  of these change, the script stops with `Changed experiment. Choose a new output directory`. Use
  `--output-root` or change `name:` in the config to start a new experiment.

## 4. Multi-GPU training

Each fit trains a 34.5 k-parameter model and fits comfortably on one GPU. The paper's experiments consist of
many independent fits (3 seeds × 3 folds per configuration), so the efficient way to use several GPUs is to run
**different fits in parallel**, one per GPU:

```bash
# 9 population-adaptation fits spread over 3 GPUs (logs in logs/)
python scripts/launch_grid.py --gpus 0 1 2 --config configs/prosgaitnet.yaml --seeds 42 52 100 --held-out all

# the same for evaluation
python scripts/launch_grid.py --gpus 0 1 2 --script evaluate.py --config configs/prosgaitnet.yaml --protocol common
```

Or pin single runs yourself: `CUDA_VISIBLE_DEVICES=1 python scripts/train.py ... --device cuda`.

Data-parallel training of a single fit (DDP) is intentionally **not** provided. It would change the effective
batch size and the order of source/target mini-batches, so the published results would no longer be reproduced.

## 5. Hyperparameters

From `configs/base.yaml`; identical to the paper's run tag `v2_50ep_lr1e-4_pat_10`.

| Setting | Value | Notes |
|---|---|---|
| Optimizer | Adam | |
| Learning rate | 1e-4 | encoder and event head |
| Domain-classifier learning rate | 3e-4 | GRL arms |
| Weight decay | 1e-4 | Adam `weight_decay` (not reported in the manuscript) |
| Gradient clipping | 1.0 (L2 norm) | not reported in the manuscript |
| Batch size | 32 | source batches; each step draws one independently shuffled target batch of 32 |
| Max epochs | 50 (pretraining and adaptation) | epoch = one pass over source batches |
| Early stopping | minimum 10 epochs, patience 10 | on source-validation BCE over the 100-ms forecast |
| Checkpoint | lowest validation loss (`best.pt`) | labeled arms: target-validation BCE |
| GRL weight λ | 0.10 | |
| Dropout | 0.2 | residual blocks, attention, before the head |
| Seeds | 42, 52, 100 | loaders seeded with `seed` (source) and `seed+1` (target) |
| Input / output | 1 s × 16 channels → 10 × 6 | stride 100 ms |
| Soft label kernel | 0.1 0.3 0.7 1.0 0.7 0.3 0.1 | |

### Losses

- **Event loss:** mean binary cross-entropy with logits over batch × 10 steps × 6 events (`src/losses/losses.py`).
- **Domain loss:** ½ (CE(source → 0) + CE(target → 1)) of the domain classifier. A gradient reversal layer
  multiplies the encoder's gradient by −λ.
- **Population adaptation** backpropagates *event loss (source) + domain loss*. Target batches also update the
  target BatchNorm statistics.
- **JS** uses event loss (source) + event loss (labeled target). **JS + AdaBN + GRL** adds the domain loss on the
  unlabeled target stream.

### Runtime (measured on CPU, Intel laptop, Windows 11, PyTorch 2.10 CPU build)

| Stage | Time per epoch |
|---|---|
| Source pretraining (1,081 steps) | ~2 min |
| Population adaptation (1,081 steps, source + target forward) | ~4 min |

A full fit stops after 15–50 epochs. On a GPU each epoch takes seconds (about 20 s per adaptation epoch in the
Colab logs).

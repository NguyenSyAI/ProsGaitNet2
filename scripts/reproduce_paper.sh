#!/usr/bin/env bash
# Reproduce every experiment of the ProsGaitNet paper, in order.
# Long-running: ~170 fits (minutes each on GPU). Every step resumes and skips completed work, so it is safe to
# re-run after an interruption. Use scripts/launch_grid.py to spread steps 3-6 over several GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
SEEDS="42 52 100"
DEVICE=${DEVICE:-auto}

echo "== 1. Data (download + verify; or rebuild from raw with scripts/prepare_data.py)"
$PY scripts/download_data.py

echo "== 2. Source pretraining (RQ1 baseline and initialization of all adapted models)"
$PY scripts/train.py --config configs/source_pretrain.yaml --seeds $SEEDS --device $DEVICE

echo "== 3. Population adaptation and component ablations (RQ2)"
for cfg in prosgaitnet ablation_adabn_only ablation_grl_only; do
  $PY scripts/train.py --config configs/$cfg.yaml --seeds $SEEDS --held-out all --device $DEVICE
done

echo "== 4. Encoder ablations (Table II)"
for cfg in ablation_cnn ablation_cnn_gru; do
  $PY scripts/train.py --config configs/$cfg.yaml --stage source_pretrain --seeds $SEEDS --device $DEVICE
  $PY scripts/train.py --config configs/$cfg.yaml --seeds $SEEDS --held-out all --device $DEVICE
done

echo "== 5. Label budgets (RQ4)"
for budget in 10 50 100; do
  for arm in target_only joint_supervised joint_population; do
    $PY scripts/train.py --config configs/label_budget.yaml --arm $arm --budget $budget --seeds $SEEDS --held-out all --device $DEVICE
  done
done

echo "== 6. Forecast horizons (Fig. 8)"
for h in 200 300 500; do
  $PY scripts/train.py --config configs/horizon_${h}ms.yaml --stage horizon_source --seeds $SEEDS --device $DEVICE
  $PY scripts/train.py --config configs/horizon_${h}ms.yaml --seeds $SEEDS --held-out all --device $DEVICE
done

echo "== 7. Evaluation"
# Table I (0 / 10 / 90-s personalization on common windows)
$PY scripts/evaluate.py --config configs/source_pretrain.yaml --protocol common --seeds $SEEDS --device $DEVICE
for cfg in prosgaitnet ablation_adabn_only ablation_grl_only; do
  $PY scripts/evaluate.py --config configs/$cfg.yaml --protocol common --seeds $SEEDS --device $DEVICE
done
for budget in 10 50 100; do
  for arm in target_only joint_supervised joint_population; do
    $PY scripts/evaluate.py --config configs/label_budget.yaml --arm $arm --budget $budget --protocol common --seeds $SEEDS --device $DEVICE
  done
done
# Table II (main protocol)
for cfg in ablation_cnn ablation_cnn_gru prosgaitnet; do
  $PY scripts/evaluate.py --config configs/$cfg.yaml --protocol main --seeds $SEEDS --device $DEVICE
done
# RQ3 transfer across speeds and prostheses (Fig. 6)
$PY scripts/evaluate.py --config configs/prosgaitnet.yaml --protocol transfer --seeds $SEEDS --device $DEVICE
# Forecast horizons, per lead band (Fig. 8, without personalization)
for h in 200 300 500; do
  $PY scripts/evaluate.py --config configs/horizon_${h}ms.yaml --protocol horizon --seeds $SEEDS --device $DEVICE
done

echo "== 8. Cohort tables"
$PY scripts/summarize.py --results results/common
$PY scripts/summarize.py --results results/main
echo "Done. Compare with docs/results.md."

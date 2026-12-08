# Checkpoints

Training writes here. The contents are git-ignored; only this README is tracked.

```
checkpoints/
├── prosgaitnet/                     configs/source_pretrain.yaml + configs/prosgaitnet.yaml
│   └── seed_42/
│       ├── source_pretrain/         source-only model (labeled unimpaired gait)
│       ├── held_out_T01/            population adaptation, T01 held out (T02, T03 unlabeled)
│       ├── held_out_T02/
│       └── held_out_T03/
├── adabn_only/  grl_only/           RQ2 component ablations (reuse prosgaitnet/seed_*/source_pretrain)
├── arch_cnn/  arch_cnn_gru/         encoder ablations (own source pretraining)
├── label_budget_010pct/<arm>/…      RQ4 arms: target_only | joint_supervised | joint_population
├── label_budget_050pct/…  label_budget_100pct/…
└── horizon_200ms/  horizon_300ms/  horizon_500ms/
```

## Files in each fit folder

| File | Content |
|---|---|
| `best.pt` | checkpoint with the lowest validation event loss: `model_state_dict`, `optimizer_state_dict`, `config`, `epoch`, `best_epoch`, `best_validation_event_loss`, `history`, RNG states (`torch_rng`, `numpy_rng`, `python_rng`, `cuda_rng`, `loader_rng`) |
| `last.pt` | same content for the last finished epoch (used to resume) |
| `history.json` | per-epoch training losses (source BCE, target BCE, domain CE, domain accuracy) and validation loss |
| `run_contract.json` | configuration, data identity, dataset sizes, SHA-256 of the initialization checkpoint |
| `training_complete.json` | written when early stopping or the epoch cap ends the fit |

Use `best.pt` for evaluation and inference. Convert it to a compact release file with
`scripts/export_pretrained.py`.

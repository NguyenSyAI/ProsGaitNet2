"""Example 3: load a model, inspect its metadata and run a forward pass on a dummy input.

    python examples/03_load_and_inspect_model.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import load_model  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else 'pretrained_models/prosgaitnet_seed42_heldout-T02.pt'
model, meta = load_model(path)

print('file              :', path)
for key in ('architecture', 'population_bn', 'gradient_reversal', 'forecast_steps', 'seed', 'held_out_user',
            'adapted_with_users', 'thresholds'):
    print(f'{key:<18}:', meta.get(key))
print('feature order     :', ', '.join(meta.get('feature_columns', [])))
trainable = sum(p.numel() for n, p in model.named_parameters() if not n.startswith('domain_head'))
domain = sum(p.numel() for n, p in model.named_parameters() if n.startswith('domain_head'))
print(f'parameters        : {trainable:,} (+{domain:,} training-only domain classifier)')

x = torch.randn(4, 100, 16)                       # [batch, 1 s at 100 Hz, 16 standardized channels]
with torch.no_grad():
    out = model(x, 'target')
print('event_logits shape:', tuple(out['event_logits'].shape), '-> sigmoid = P(event at +10..+100 ms)')
print('features shape    :', tuple(out['features'].shape))
print(model)

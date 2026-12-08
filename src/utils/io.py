"""JSON and checkpoint helpers used by training and evaluation.

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import json
from pathlib import Path

import numpy as np
import torch


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 9, `ablation_json` (verbatim)
def ablation_json(value):
    if isinstance(value, dict): return {str(k):ablation_json(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [ablation_json(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 9, `atomic_ablation_json` (verbatim)
def atomic_ablation_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(ablation_json(value), indent=2))
    temporary.replace(path)


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 9, `save_training_checkpoint_v32` (verbatim)
def save_training_checkpoint_v32(path, checkpoint):
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)

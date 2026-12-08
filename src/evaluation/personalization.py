"""Personalization: re-estimate target BN statistics from a short unlabeled walk (weights fixed).

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import torch
from torch import nn

from src.models.prosgaitnet import DomainBatchNormV23


# Source: ProsGaitNet_S1_Run09_Own_User_AdaBN_10s_90s.ipynb, Cell 9, `rq3_recalibrate_bn` (verbatim)
def rq3_recalibrate_bn(model, windows, domain, device):
    """Reset only active BN buffers and estimate them from unlabeled 1-s windows."""
    # Match the previous AdaBN protocol with one window per batch and cumulative
    # batch statistics. Keep dropout disabled while the BN layers update.
    model.eval()
    bn = [layer for layer in model.modules()
          if isinstance(layer, (DomainBatchNormV23, nn.BatchNorm1d))]
    if not bn:
        raise ValueError('No BN layers to recalibrate.')
    previous_momenta = [layer.momentum for layer in bn]
    try:
        with torch.no_grad():
            for layer in bn:
                if isinstance(layer, DomainBatchNormV23):
                    getattr(layer, f'{domain}_mean').zero_()
                    getattr(layer, f'{domain}_var').fill_(1)
                    getattr(layer, f'{domain}_count').zero_()
                else:
                    layer.reset_running_stats()
                layer.momentum = None
                layer.train()
            for window in torch.as_tensor(windows, device=device).split(1):
                model(window, domain)
    finally:
        for layer, momentum in zip(bn, previous_momenta):
            layer.momentum = momentum
        model.eval()


# Source: ProsGaitNet_S1_Run09_Own_User_AdaBN_10s_90s.ipynb, Cell 11, `_publication_personalization_bn_buffers` (verbatim)
def _publication_personalization_bn_buffers(model):
    """Enumerate only the running buffers of the branch scored on target."""
    allowed = set()
    for name, layer in model.named_modules():
        if isinstance(layer, DomainBatchNormV23):
            allowed.update(f'{name}.{buffer}' for buffer in ('target_mean', 'target_var', 'target_count'))
        elif isinstance(layer, nn.BatchNorm1d):
            allowed.update(f'{name}.{buffer}' for buffer in ('running_mean', 'running_var', 'num_batches_tracked'))
    return allowed

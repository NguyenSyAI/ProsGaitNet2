"""Training losses used by ProsGaitNet.

* Event loss: binary cross-entropy with logits over all 10 forecast steps x 6 events, averaged
  (manuscript Eq. 5; soft targets from the 7-sample kernel).
* Domain loss: mean of the source and target cross-entropies of the two-class domain classifier
  (manuscript Eq. 7). Its gradient reaches the encoder through the gradient reversal layer.
"""
import torch
from torch.nn import functional as F


def event_loss(logits, soft_targets):
    """Unweighted BCE with logits, averaged over batch, horizon and events."""
    return F.binary_cross_entropy_with_logits(logits, soft_targets)


def domain_adversarial_loss(source_logits, target_logits):
    """Return (0.5 * (CE_source + CE_target), balanced domain accuracy)."""
    device = source_logits.device
    source_ids = torch.zeros(len(source_logits), dtype=torch.long, device=device)
    target_ids = torch.ones(len(target_logits), dtype=torch.long, device=device)
    loss = .5 * (F.cross_entropy(source_logits, source_ids) + F.cross_entropy(target_logits, target_ids))
    accuracy = .5 * ((source_logits.argmax(1) == source_ids).float().mean()
                     + (target_logits.argmax(1) == target_ids).float().mean())
    return loss, accuracy

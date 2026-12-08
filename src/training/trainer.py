"""Source pretraining and unlabeled population adaptation (AdaBN, GRL, or both); resumable at epoch boundaries.

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import hashlib
import io
import json
import random
import time
import zipfile
from copy import copy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from src.losses.losses import domain_adversarial_loss, event_loss
from src.models.prosgaitnet import DomainBatchNormV23, PublicationForecast, PublicationHorizonForecast, ReverseGradientV23
from src.utils.constants import SCORED_STEPS_V31
from src.utils.io import ablation_json, atomic_ablation_json, save_training_checkpoint_v32


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 9, `initialize_target_statistics_v32` (verbatim)
def initialize_target_statistics_v32(model, loader, device):
    """Estimate initial target BN statistics using fitting IMUs alone."""
    layers = [module for module in model.modules() if isinstance(module, DomainBatchNormV23)]
    if not layers:
        raise ValueError('The proposed model requires domain-specific BN layers.')
    momenta = [layer.momentum for layer in layers]
    model.eval()
    with torch.no_grad():
        for layer in layers:
            layer.target_mean.zero_()
            layer.target_var.fill_(1)
            layer.target_count.zero_()
            layer.momentum = None
            layer.train()
        for batch in loader:
            model(batch['x'].to(device), 'target')
    for layer, momentum in zip(layers, momenta):
        layer.momentum = momentum
    model.eval()


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 9, `validation_horizon_v32` (verbatim)
@torch.no_grad()
def validation_horizon_v32(model, loader, device):
    """Select checkpoints on the same first 100 ms of source validation."""
    model.eval()
    total = entries = 0
    for batch in loader:
        logits = model(batch['x'].to(device), 'source')['event_logits'][:, :SCORED_STEPS_V31]
        target = batch['event_soft'].to(device)
        total += float(F.binary_cross_entropy_with_logits(logits, target, reduction='sum'))
        entries += target.numel()
    event_loss = total / entries
    if not np.isfinite(event_loss):
        raise FloatingPointError('Nonfinite first-100-ms source validation BCE.')
    return {'event_loss': event_loss}


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 9, `fit_publication` (verbatim)
def fit_publication(directory, datasets, config, identity, device, initialization=None, *,
                    model_factory=PublicationForecast, validation_fn=validation_horizon_v32):
    """Fit one source-only or unlabeled-domain model and resume at epoch boundaries."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    source, validation = datasets['source_train'], datasets['validation']
    target = datasets.get('target_train')
    adapted = target is not None
    population_bn = adapted and config.get('population_bn', True)
    gradient_reversal = adapted and config.get('gradient_reversal', True)
    if any(len(data) == 0 for data in datasets.values() if data is not None):
        raise ValueError('Fitting and validation datasets must be nonempty.')
    epochs, minimum, patience = (config[key] for key in ('epochs', 'minimum_epochs', 'patience'))
    if not 1 <= minimum <= epochs or patience < 1:
        raise ValueError('Use a positive patience and minimum epochs within the epoch cap.')
    contract = directory / 'run_contract.json'
    best_path, last_path = directory / 'best.pt', directory / 'last.pt'
    done = directory / 'training_complete.json'
    previous_hash = hashlib.sha256(Path(initialization).read_bytes()).hexdigest() if initialization else None
    run = dict(config=config, identity=identity, initialization_sha256=previous_hash,
               dataset_sizes={key: len(data) for key, data in datasets.items() if data is not None})
    if contract.is_file():
        if json.loads(contract.read_text()) != ablation_json(run):
            raise ValueError(f'Changed experiment. Choose a new output directory: {directory}')
    else:
        if any(path.is_file() for path in (best_path, last_path, done)):
            raise ValueError(f'Saved checkpoints lack their original run contract: {directory}')
        atomic_ablation_json(contract, run)
    if done.is_file():
        if not best_path.is_file() or not last_path.is_file():
            raise FileNotFoundError(f'Completed run is missing checkpoints: {directory}')
        print('Already complete:', directory, flush=True)
        return best_path

    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    generators = {'source': torch.Generator().manual_seed(seed)}
    options = dict(batch_size=config['batch_size'], num_workers=0, pin_memory=device.type == 'cuda')
    source_loader = DataLoader(source, shuffle=True, generator=generators['source'], **options)
    validation_loader = DataLoader(validation, shuffle=False, **options)
    if adapted:
        generators['target'] = torch.Generator().manual_seed(seed + 1)
        target_loader = DataLoader(target, shuffle=True, generator=generators['target'], **options)

    model = model_factory(config['architecture'])
    if initialization is not None:
        initial = torch.load(initialization, map_location='cpu', weights_only=False)
        model.load_state_dict(initial['model_state_dict'])
    if adapted:
        model.enable_adaptation(population_bn=population_bn, gradient_reversal=gradient_reversal)
    model.to(device)
    domain_parameters = set(model.domain_head.parameters()) if gradient_reversal else set()
    groups = [dict(params=[p for p in model.parameters() if p not in domain_parameters],
                   lr=config['learning_rate'])]
    if gradient_reversal:
        groups.append(dict(params=model.domain_head.parameters(), lr=config['domain_learning_rate']))
    optimizer = torch.optim.Adam(groups, weight_decay=config['weight_decay'])
    first_epoch, best_epoch, best_score, history = 1, 0, float('inf'), []
    if last_path.is_file():
        saved = torch.load(last_path, map_location='cpu', weights_only=False)
        model.load_state_dict(saved['model_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        history, best_epoch = saved['history'], saved['best_epoch']
        best_score = saved['best_validation_event_loss']
        first_epoch = saved['epoch'] + 1
        # The last checkpoint commits the epoch. Recover an interrupted best write.
        if best_epoch == saved['epoch']:
            save_training_checkpoint_v32(best_path, saved)
        elif not best_path.is_file():
            raise FileNotFoundError(f'Missing best checkpoint for epoch {best_epoch}: {directory}')
        random.setstate(saved['python_rng'])
        np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        for name, generator in generators.items():
            generator.set_state(saved['loader_rng'][name])
        print(f'Resuming {directory} after epoch {saved["epoch"]}', flush=True)
    elif population_bn:
        initialize_target_statistics_v32(model, DataLoader(target, shuffle=False, **options), device)

    print(f'{directory} | source={len(source):,} unlabeled target={len(target) if adapted else 0:,} '
          f'validation={len(validation):,} steps/epoch={len(source_loader):,}', flush=True)
    for epoch in range(first_epoch, epochs + 1):
        if history and history[-1]['epoch'] >= minimum and history[-1]['epoch'] - best_epoch >= patience:
            break
        started = time.perf_counter()
        model.train()
        target_iterator = iter(target_loader) if adapted else None
        totals = torch.zeros(3, device=device)
        target_draws = 0
        for batch in source_loader:
            optimizer.zero_grad(set_to_none=True)
            result = model(batch['x'].to(device), 'source')
            event_bce = event_loss(result['event_logits'], batch['event_soft'].to(device))
            domain_ce = domain_accuracy = event_bce.new_zeros(())
            if adapted:
                other = next(target_iterator, None)
                if other is None:
                    target_iterator = iter(target_loader)
                    other = next(target_iterator)
                with torch.set_grad_enabled(gradient_reversal):
                    target_result = model(other['x'].to(device), 'target')
                target_draws += len(other['x'])
            if gradient_reversal:
                features = torch.cat((result['features'], target_result['features']))
                logits = model.domain_head(ReverseGradientV23.apply(features, config['grl_weight']))
                source_logits, target_logits = logits.split((len(batch['x']), len(other['x'])))
                domain_ce, domain_accuracy = domain_adversarial_loss(source_logits, target_logits)
            (event_bce + domain_ce).backward()
            nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack((event_bce.detach(), domain_ce.detach(), domain_accuracy.detach()))
        event_bce, domain_ce, accuracy = (totals / len(source_loader)).tolist()
        metrics = validation_fn(model, validation_loader, device)
        score = metrics['event_loss']
        if score < best_score:
            best_epoch, best_score = epoch, score
        train = dict(source_BCE=event_bce, target_BCE=0., domain_CE=domain_ce,
                     domain_accuracy=accuracy, event_loss=event_bce, loss=event_bce + domain_ce)
        history.append(dict(epoch=epoch, train=train, validation=metrics,
                            optimizer_steps=len(source_loader), target_windows_forwarded=target_draws,
                            supervised_target_entries=0))
        checkpoint = dict(
            config=config, epoch=epoch, best_epoch=best_epoch, best_validation_event_loss=best_score,
            history=history, model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
            torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
            loader_rng={name: generator.get_state() for name, generator in generators.items()},
        )
        save_training_checkpoint_v32(last_path, checkpoint)
        if best_epoch == epoch:
            save_training_checkpoint_v32(best_path, checkpoint)
        atomic_ablation_json(directory / 'history.json', history)
        print(f'Epoch {epoch:02d}/{epochs} | source BCE={event_bce:.4f} | domain CE={domain_ce:.4f} | '
              f'domain acc={accuracy:.3f} | source val BCE={score:.4f} | best={best_epoch} | '
              f'{time.perf_counter() - started:.1f}s', flush=True)
    atomic_ablation_json(directory / 'history.json', history)
    atomic_ablation_json(done, dict(epochs_completed=history[-1]['epoch'], best_epoch=best_epoch,
                                   best_validation_event_loss=best_score))
    return best_path


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 9, `validate_publication_horizon` (verbatim)
@torch.no_grad()
def validate_publication_horizon(model, loader, device):
    """Select checkpoints by event BCE over the entire configured source horizon."""
    model.eval()
    total = entries = 0
    for batch in loader:
        target = batch['event_soft'].to(device)
        logits = model(batch['x'].to(device), 'source')['event_logits']
        total += float(F.binary_cross_entropy_with_logits(logits, target, reduction='sum'))
        entries += target.numel()
    event_loss = total / entries
    if not np.isfinite(event_loss):
        raise FloatingPointError('Nonfinite full-horizon source validation BCE.')
    return {'event_loss': event_loss}


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 9, `fit_publication_horizon` (verbatim)
def fit_publication_horizon(directory, datasets, config, identity, device, initialization=None):
    """Fit full-horizon BCE and, for LOSO folds, the same AdaBN and GRL as Run 3."""
    forecast_steps = config['forecast_steps']
    if config['architecture'] != 'cnn_gru_attention' or forecast_steps not in (20, 30, 50):
        raise ValueError('Run 10 fits the CNN–GRU–attention model at 200, 300, or 500 ms.')
    target = datasets.get('target_train')
    if (initialization is not None) != (target is not None):
        raise ValueError('Pretrain from scratch on source and initialize each target fold from that fit.')
    for key in ('source_train', 'validation'):
        if datasets[key].target_steps != forecast_steps:
            raise ValueError(f'{key} does not contain the configured forecast horizon.')
    if target is not None and (target.include_labels or not config.get('population_bn', True)
                               or not config.get('gradient_reversal', True)):
        raise ValueError('Run 10 adaptation requires unlabeled target IMUs, population BN, and GRL.')

    def model_factory(_architecture):
        return PublicationHorizonForecast(forecast_steps)

    return fit_publication(
        directory, datasets, config, identity, device, initialization=initialization,
        model_factory=model_factory, validation_fn=validate_publication_horizon,
    )

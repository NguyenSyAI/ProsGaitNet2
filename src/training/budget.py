"""Labeled training arms: target only, joint supervised (JS), and JS + AdaBN + GRL (semi-supervised).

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

from src.models.prosgaitnet import DomainBatchNormV23, PublicationForecast, ReverseGradientV23
from src.training.trainer import initialize_target_statistics_v32
from src.utils.constants import INPUT_SAMPLES_V31, SCORED_STEPS_V31
from src.utils.io import ablation_json, atomic_ablation_json, save_training_checkpoint_v32


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 9, `publication_budget_fit_inputs` (verbatim)
def publication_budget_fit_inputs(datasets, arm):
    """Select the views used for fitting and labeled checkpoint validation."""
    keys = {
        'target_only': ('target_only_train', 'target_only_validation'),
        'joint_supervised': ('source_train', 'target_labeled', 'validation'),
        'joint_population': ('source_train', 'target_labeled', 'target_unlabeled', 'validation'),
    }
    if arm not in keys:
        raise ValueError(f'Unknown Run 8 fitting arm: {arm}')
    return {name: datasets[name] for name in keys[arm]}


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 9, `publication_budget_check_split` (verbatim)
def publication_budget_check_split(fit_sets, validation):
    """Require disjoint history and forecast spans, including within a recording."""
    span = INPUT_SAMPLES_V31 + SCORED_STEPS_V31
    validation_starts = {
        name: validation.index[validation.index[:, 0] == row, 1]
        for row, name in enumerate(validation.names)
    }
    for dataset in fit_sets.values():
        for row, name in enumerate(dataset.names):
            starts = validation_starts.get(name)
            if starts is None or not len(starts):
                continue
            fit = np.sort(dataset.index[dataset.index[:, 0] == row, 1])
            nearest = np.searchsorted(fit, starts + span, side='left') - 1
            candidates = nearest >= 0
            if np.any(fit[nearest[candidates]] + span > starts[candidates]):
                raise ValueError(f'Run 8 fitting and validation windows overlap: {name}')


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 9, `publication_budget_repeat` (verbatim)
def publication_budget_repeat(loader):
    """Reshuffle a fitting loader when needed without caching batches."""
    while True:
        yield from loader


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 9, `publication_budget_labeled_target` (verbatim)
def publication_budget_labeled_target(model, x, layers):
    """Use target batch moments without upweighting labeled prefixes in running BN."""
    statistics = [(layer.target_mean, layer.target_var, layer.target_count) for layer in layers]
    try:
        for layer, (_, _, count) in zip(layers, statistics):
            layer.target_mean = layer.target_var = None
            layer.target_count = torch.zeros_like(count)
        return model(x, 'target')['event_logits']
    finally:
        for layer, buffers in zip(layers, statistics):
            layer.target_mean, layer.target_var, layer.target_count = buffers


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 9, `publication_budget_validation` (verbatim)
@torch.no_grad()
def publication_budget_validation(model, loader, device):
    """Compute entry-weighted BCE on the labeled fitting-user validation windows."""
    model.eval()
    total = entries = 0
    for batch in loader:
        target = batch['event_soft'].to(device)
        logits = model(batch['x'].to(device), 'target')['event_logits']
        total += float(F.binary_cross_entropy_with_logits(logits, target, reduction='sum'))
        entries += target.numel()
    score = total / entries
    if not np.isfinite(score):
        raise FloatingPointError('Nonfinite Run 8 target validation event BCE.')
    return {'event_loss': score}


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 9, `publication_budget_epoch` (verbatim)
def publication_budget_epoch(model, loaders, main_key, optimizer, config, device):
    """Run the natural epoch for target-only, or the matched source epoch for joint fits."""
    target_only = config['arm'] == 'target_only'
    population = config['arm'] == 'joint_population'
    labeled = None if target_only else publication_budget_repeat(loaders['target_labeled'])
    unannotated = publication_budget_repeat(loaders['target_unlabeled']) if population else None
    bn_layers = [layer for layer in model.net.modules() if isinstance(layer, DomainBatchNormV23)]
    totals = torch.zeros(4, device=device)
    labeled_windows = unlabeled_windows = supervised_entries = 0
    model.train()

    for batch in loaders[main_key]:
        optimizer.zero_grad(set_to_none=True)
        x = batch['x'].to(device)
        zero = x.new_zeros(())
        source_loss = domain_loss = domain_accuracy = zero

        if target_only:
            targets = batch['event_soft'].to(device)
            target_logits = model(x, 'target')['event_logits']
        else:
            labeled_batch = next(labeled)
            labeled_x = labeled_batch['x'].to(device)
            targets = labeled_batch['event_soft'].to(device)
            if population:
                # Only the full, signal-only view updates population target buffers.
                # The supervised target forward uses moments from its own mini-batch.
                source_result = model(x, 'source')
                target_batch = next(unannotated)
                if set(target_batch) != {'x'}:
                    raise ValueError('The full adaptation stream must contain only IMU inputs.')
                target_result = model(target_batch['x'].to(device), 'target')
                target_logits = publication_budget_labeled_target(model, labeled_x, bn_layers)
                source_logits = source_result['event_logits']
                unlabeled_windows += len(target_result['features'])
                features = torch.cat((source_result['features'], target_result['features']))
                domain_logits = model.domain_head(ReverseGradientV23.apply(features, config['grl_weight']))
                source_domain, target_domain = domain_logits.split((len(x), len(target_result['features'])))
                source_ids = torch.zeros(len(source_domain), dtype=torch.long, device=device)
                target_ids = torch.ones(len(target_domain), dtype=torch.long, device=device)
                domain_loss = .5 * (F.cross_entropy(source_domain, source_ids)
                                    + F.cross_entropy(target_domain, target_ids))
                domain_accuracy = .5 * ((source_domain.argmax(1) == source_ids).float().mean()
                                        + (target_domain.argmax(1) == target_ids).float().mean())
            else:
                logits = model(torch.cat((x, labeled_x)), 'source')['event_logits']
                source_logits, target_logits = logits.split((len(x), len(labeled_x)))
            source_loss = F.binary_cross_entropy_with_logits(source_logits, batch['event_soft'].to(device))

        target_loss = F.binary_cross_entropy_with_logits(target_logits, targets)
        labeled_windows += len(targets)
        supervised_entries += targets.numel()
        (source_loss + target_loss + domain_loss).backward()
        nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'], error_if_nonfinite=True)
        optimizer.step()
        totals += torch.stack((source_loss.detach(), target_loss.detach(),
                               domain_loss.detach(), domain_accuracy.detach()))

    steps = len(loaders[main_key])
    source_bce, target_bce, domain_ce, accuracy = (totals / steps).tolist()
    train = dict(source_BCE=source_bce, target_BCE=target_bce, domain_CE=domain_ce,
                 domain_accuracy=accuracy, event_loss=source_bce + target_bce,
                 loss=source_bce + target_bce + domain_ce)
    return dict(train=train, optimizer_steps=steps, target_labeled_windows_forwarded=labeled_windows,
                target_unlabeled_windows_forwarded=unlabeled_windows,
                supervised_target_entries=supervised_entries)


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 9, `fit_publication_budget` (verbatim)
def fit_publication_budget(directory, datasets, config, identity, device, initialization=None):
    """Use strictly partitioned, label-budgeted fitting and validation datasets."""
    arm = config['arm']
    selected = publication_budget_fit_inputs(datasets, arm)
    target_only = arm == 'target_only'
    population = arm == 'joint_population'
    if target_only == (initialization is not None):
        raise ValueError('Joint arms require the saved source initialization. Target-only starts from scratch.')
    main_key = 'target_only_train' if target_only else 'source_train'
    validation_key = 'target_only_validation' if target_only else 'validation'
    fit_sets = {name: dataset for name, dataset in selected.items() if name != validation_key}
    validation = selected[validation_key]
    if any(not len(dataset) for dataset in selected.values()):
        raise ValueError('Run 8 fitting and validation windows must be nonempty.')
    publication_budget_check_split(fit_sets, validation)
    fitting_recordings = set().union(*(dataset.names for dataset in fit_sets.values()))
    validation_recordings = set(validation.names)
    for key in ('test', 'target_only_test'):
        if key in datasets and (fitting_recordings | validation_recordings) & set(datasets[key].names):
            raise ValueError('Run 8 fitting and validation must exclude held-out recordings.')
    epochs, minimum, patience = (config[key] for key in ('epochs', 'minimum_epochs', 'patience'))
    if not 1 <= minimum <= epochs or patience < 1:
        raise ValueError('Use a positive patience and minimum epochs within the epoch cap.')

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    best_path, last_path = directory / 'best.pt', directory / 'last.pt'
    contract = directory / 'run_contract.json'
    done = directory / 'training_complete.json'
    initial_hash = hashlib.sha256(Path(initialization).read_bytes()).hexdigest() if initialization else None
    expected = ablation_json(dict(config=config, identity=identity, initialization_sha256=initial_hash,
                                  dataset_sizes={name: len(dataset) for name, dataset in selected.items()}))
    if contract.is_file():
        if json.loads(contract.read_text()) != expected:
            raise ValueError(f'Changed experiment. Choose a new output directory: {directory}')
    else:
        if any(path.is_file() for path in (best_path, last_path, done)):
            raise ValueError(f'Saved checkpoints lack their original run contract: {directory}')
        atomic_ablation_json(contract, expected)
    if done.is_file():
        if not best_path.is_file() or not last_path.is_file():
            raise FileNotFoundError(f'Completed fit is missing a saved checkpoint: {directory}')
        print('Already complete:', directory, flush=True)
        return best_path

    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    offsets = {'source_train': 0, 'target_only_train': 1, 'target_labeled': 1, 'target_unlabeled': 2}
    generators = {name: torch.Generator().manual_seed(seed + offsets[name]) for name in fit_sets}
    options = dict(batch_size=config['batch_size'], num_workers=0, pin_memory=device.type == 'cuda')
    loaders = {name: DataLoader(dataset, shuffle=True, generator=generators[name], **options)
               for name, dataset in fit_sets.items()}
    validation_loader = DataLoader(validation, shuffle=False, **options)
    model = PublicationForecast(config['architecture'])
    if initialization is not None:
        initial = torch.load(initialization, map_location='cpu', weights_only=False)
        model.load_state_dict(initial['model_state_dict'])
    if population:
        model.enable_adaptation(population_bn=True, gradient_reversal=True)
    model.to(device)
    groups = [dict(params=model.net.parameters(), lr=config['learning_rate'])]
    if population:
        groups.append(dict(params=model.domain_head.parameters(), lr=config['domain_learning_rate']))
    optimizer = torch.optim.Adam(groups, weight_decay=config['weight_decay'])

    first_epoch, best_epoch, best_score, history = 1, 0, float('inf'), []
    if last_path.is_file():
        saved = torch.load(last_path, map_location='cpu', weights_only=False)
        if saved['config'] != config:
            raise ValueError(f'Checkpoint configuration differs from the fit contract: {last_path}')
        model.load_state_dict(saved['model_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        history, best_epoch = saved['history'], saved['best_epoch']
        best_score = saved['best_validation_event_loss']
        first_epoch = saved['epoch'] + 1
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
    elif population:
        initial_stream = DataLoader(fit_sets['target_unlabeled'], shuffle=False,
                                    generator=torch.Generator().manual_seed(seed + 3), **options)
        initialize_target_statistics_v32(model, initial_stream, device)

    print(f'{directory} | {arm} | '
          + ' '.join(f'{name}={len(view):,}' for name, view in selected.items())
          + f' | steps/epoch={len(loaders[main_key]):,}', flush=True)
    for epoch in range(first_epoch, epochs + 1):
        if history and history[-1]['epoch'] >= minimum and history[-1]['epoch'] - best_epoch >= patience:
            break
        started = time.perf_counter()
        metrics = publication_budget_epoch(model, loaders, main_key, optimizer, config, device)
        val = publication_budget_validation(model, validation_loader, device)
        score = val['event_loss']
        if score < best_score:
            best_epoch, best_score = epoch, score
        history.append(dict(epoch=epoch, validation=val, **metrics))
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
        train = metrics['train']
        print(f'Epoch {epoch:02d}/{epochs} | source BCE={train["source_BCE"]:.4f} | '
              f'target BCE={train["target_BCE"]:.4f} | domain CE={train["domain_CE"]:.4f} | '
              f'domain acc={train["domain_accuracy"]:.3f} | target val BCE={score:.4f} | '
              f'best={best_epoch} | {time.perf_counter() - started:.1f}s', flush=True)

    atomic_ablation_json(directory / 'history.json', history)
    atomic_ablation_json(done, dict(epochs_completed=history[-1]['epoch'], best_epoch=best_epoch,
                                   best_validation_event_loss=best_score))
    return best_path

"""Build ProsGaitNet models and load any of the three checkpoint formats.

Formats
-------
1. Release file (``pretrained_models/*.pt``): dict with ``format='prosgaitnet_release_v1'``,
   ``state_dict``, ``thresholds``, ``scaler_mean``/``scaler_std`` and provenance metadata.
2. Training checkpoint (``best.pt`` / ``last.pt``): dict with ``model_state_dict``, ``config``,
   ``epoch``, ``history``, optimizer and RNG states.
3. Personalized snapshot (``personalized.pt``): a bare ``state_dict``.
"""
import hashlib
import json
from pathlib import Path

import torch

from src.models.prosgaitnet import PublicationForecast, PublicationHorizonForecast
from src.utils.constants import (FEATURE_COLUMNS, FS, INPUT_SAMPLES_V31, LABEL_COLUMNS, SOURCE_SCALER_MEAN,
                                 SOURCE_SCALER_STD)

RELEASE_FORMAT = 'prosgaitnet_release_v1'


def build_model(architecture='cnn_gru_attention', *, population_bn=False, gradient_reversal=False,
                forecast_steps=10):
    """Create a model with the requested adaptation modules (no weights loaded)."""
    if forecast_steps == 10:
        model = PublicationForecast(architecture)
    else:
        if architecture != 'cnn_gru_attention':
            raise ValueError('Horizon models use the CNN-GRU-attention encoder.')
        model = PublicationHorizonForecast(forecast_steps)
    if population_bn or gradient_reversal:
        model.enable_adaptation(population_bn=population_bn, gradient_reversal=gradient_reversal)
    return model


def describe_state_dict(state):
    """Infer architecture, adaptation modules and horizon from parameter names and shapes."""
    keys = set(state)
    if not any(k.startswith('net.gru.') for k in keys):
        architecture = 'cnn'
    elif not any(k.startswith('net.attention.') for k in keys):
        architecture = 'cnn_gru'
    else:
        architecture = 'cnn_gru_attention'
    return dict(
        architecture=architecture,
        population_bn=any(k.endswith('.target_mean') for k in keys),
        gradient_reversal=any(k.startswith('domain_head.') for k in keys),
        forecast_steps=int(state['net.event_head.weight'].shape[0] // len(LABEL_COLUMNS)),
    )


def _read(path):
    obj = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(obj, dict) and obj.get('format') == RELEASE_FORMAT:
        return obj['state_dict'], obj
    if isinstance(obj, dict) and 'model_state_dict' in obj:
        return obj['model_state_dict'], {'config': obj.get('config'), 'epoch': obj.get('epoch'),
                                         'best_epoch': obj.get('best_epoch')}
    return obj, {}


def load_model(path, device='cpu'):
    """Load a release file, training checkpoint or personalized snapshot. Returns (model, metadata).

    Models with population BN are set to infer with the *target* BN statistics, as in the paper.
    """
    state, meta = _read(path)
    spec = describe_state_dict(state)
    model = build_model(**spec)
    model.load_state_dict(state, strict=True)
    model.inference_domain = 'target' if spec['population_bn'] else 'source'
    meta = dict(meta, **spec)
    meta.setdefault('thresholds', None)
    meta.setdefault('scaler_mean', SOURCE_SCALER_MEAN)
    meta.setdefault('scaler_std', SOURCE_SCALER_STD)
    return model.to(device).eval(), meta


def export_release(checkpoint, thresholds, output, **provenance):
    """Write a compact release file (weights, thresholds, scaler, provenance) from a training checkpoint."""
    state, meta = _read(checkpoint)
    spec = describe_state_dict(state)
    if isinstance(thresholds, (str, Path)):
        thresholds = json.loads(Path(thresholds).read_text())
    if list(thresholds) != LABEL_COLUMNS:
        thresholds = {event: float(thresholds[event]) for event in LABEL_COLUMNS}
    release = dict(
        format=RELEASE_FORMAT,
        state_dict={k: v.detach().cpu().clone() for k, v in state.items()},
        thresholds={k: float(v) for k, v in thresholds.items()},
        scaler_mean=provenance.pop('scaler_mean', SOURCE_SCALER_MEAN),
        scaler_std=provenance.pop('scaler_std', SOURCE_SCALER_STD),
        feature_columns=FEATURE_COLUMNS, event_columns=LABEL_COLUMNS,
        sample_rate_hz=FS, input_samples=INPUT_SAMPLES_V31,
        **spec,  # architecture, population_bn, gradient_reversal, forecast_steps
        training=dict(meta.get('config') or {}, best_epoch=meta.get('best_epoch')),
        source_checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        **provenance,
    )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(release, output)
    return output

"""Reproduction tests against the published data and results. Skipped when the data are not downloaded.

Run everything:            python -m pytest tests -q
Skip the slow ones:        python -m pytest tests -q -m "not slow"
"""
import json
import subprocess
import sys
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.constants import PUBLISHED_DATA_FINGERPRINTS  # noqa: E402

PREPARED = ROOT / 'data' / 'prepared_100hz'
RAW = ROOT / 'data' / 'raw'
MODEL = ROOT / 'pretrained_models' / 'prosgaitnet_seed42_heldout-T02.pt'
needs_data = pytest.mark.skipif(not PREPARED.exists(), reason='data/prepared_100hz not downloaded')


@pytest.fixture(scope='module')
def data():
    from src.datasets import load_study_data
    return load_study_data(PREPARED)


@needs_data
def test_prepared_data_and_split(data):
    assert data['data_fingerprints'] == PUBLISHED_DATA_FINGERPRINTS
    assert len(data['source_train']) == 21 and len(data['source_validation']) == 5
    assert {u: len(f['test']) for u, f in data['folds'].items()} == {'target_data1': 10, 'target_data2': 9,
                                                                       'target_data3': 9}
    from src.datasets import publication_datasets
    views = publication_datasets(data)
    assert (len(views['source_train']), len(views['validation'])) == (34574, 8851)


@pytest.mark.slow
@pytest.mark.skipif(not (RAW / 'soft_label_healthy_dataset').exists(), reason='raw data not downloaded')
def test_rebuild_prepared_from_raw(tmp_path):
    from src.datasets.raw import prepare_dataset
    _, identical = prepare_dataset(RAW / 'soft_label_healthy_dataset', RAW / 'prosthesis_dataset',
                                   tmp_path / 'prepared_100hz', verbose=False)
    assert identical


@pytest.mark.slow
@needs_data
@pytest.mark.skipif(not MODEL.is_file(), reason='released model missing')
def test_common_protocol_reproduces_paper(tmp_path):
    """Published Run 9 log for seed 42 / T02: F1 0.7677/0.7583/0.8000 (+/-20) and 0.8997/0.8743/0.9172 (+/-50)."""
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'evaluate.py'), '--checkpoint', str(MODEL),
                    '--held-out', 'T02', '--protocol', 'common', '--results-root', str(tmp_path), '--device', 'cpu'],
                   check=True, cwd=ROOT)
    expected = {0: (0.7677, 0.8997), 10: (0.7583, 0.8743), 90: (0.8000, 0.9172)}
    for seconds, (f1_20, f1_50) in expected.items():
        summary = pd.read_csv(next(tmp_path.rglob(f'setup_{seconds:03d}s/summary.csv'))).iloc[0]
        assert abs(summary['event_macro_f1'] - f1_20) < 6e-4
        assert abs(summary['event_macro_f1_at_50ms'] - f1_50) < 6e-4
    thresholds = json.loads(next(tmp_path.rglob('setup_000s/thresholds.json')).read_text())
    assert thresholds == {'HS': 0.5, 'P1': 0.5, 'P2': 0.3, 'P3': 0.3, 'P4': 0.45, 'TO': 0.45}


@needs_data
def test_training_runs_and_resumes(data, tmp_path):
    """Two short epochs on a subset: checkpoints, contract, resume and loading all work."""
    from src.datasets import publication_datasets
    from src.models import load_model
    from src.training import fit_publication

    views = publication_datasets(data, 'target_data2')
    small = {}
    for key in ('source_train', 'validation', 'target_train'):
        view = copy(views[key])
        view.index = view.index[:: max(1, len(view.index) // 256)][:256]
        small[key] = view
    config = dict(architecture='cnn_gru_attention', epochs=1, minimum_epochs=1, patience=1, batch_size=32,
                  learning_rate=1e-4, domain_learning_rate=3e-4, weight_decay=1e-4, gradient_clip_norm=1.0,
                  grl_weight=0.10, seed=42)
    source = fit_publication(tmp_path / 'src', {k: small[k] for k in ('source_train', 'validation')}, config,
                             dict(stage='test'), torch.device('cpu'))
    adapted = fit_publication(tmp_path / 'pop', small, config, dict(stage='test'), torch.device('cpu'),
                              initialization=source)
    assert (tmp_path / 'pop' / 'training_complete.json').is_file()
    assert fit_publication(tmp_path / 'pop', small, config, dict(stage='test'), torch.device('cpu'),
                           initialization=source) == adapted                           # completed fit is reused
    model, meta = load_model(adapted)
    assert meta['population_bn'] and meta['gradient_reversal']


@needs_data
@pytest.mark.skipif(not MODEL.is_file(), reason='released model missing')
def test_inference_on_prepared_trial():
    from src.inference import ProsGaitNetPredictor, load_prepared_trial
    predictor = ProsGaitNetPredictor(MODEL, device='cpu')
    walk, _ = load_prepared_trial(PREPARED, 'data2/target_data2/imu_2026_My_pros_normal1.csv')
    assert predictor.personalize([walk], seconds_per_trial=90) == 90
    trial, refs = load_prepared_trial(PREPARED, 'data2/target_data2/imu_2026_My_pros_slow_1.csv')
    events, forecasts = predictor.predict_trial(trial, start_s=10)
    assert forecasts['probabilities'].shape[1:] == (10, 6)
    assert set(events.event) == {'HS', 'P1', 'P2', 'P3', 'P4', 'TO'}
    assert events.lead_ms.between(10, 100).all()

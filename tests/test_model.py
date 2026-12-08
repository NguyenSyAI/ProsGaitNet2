"""Unit tests that need no data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation.decoding import match_event_times  # noqa: E402
from src.evaluation.personalization import _publication_personalization_bn_buffers, rq3_recalibrate_bn  # noqa: E402
from src.inference import EventDecoder, resample_to_100hz  # noqa: E402
from src.losses import domain_adversarial_loss, event_loss  # noqa: E402
from src.models import ReverseGradientV23, build_model, describe_state_dict  # noqa: E402
from src.utils.constants import LABEL_COLUMNS  # noqa: E402


def n_params(model, include_domain=False):
    return sum(p.numel() for n, p in model.named_parameters() if include_domain or not n.startswith('domain_head'))


@pytest.mark.parametrize('arch,expected', [('cnn', 24884), ('cnn_gru', 31220), ('cnn_gru_attention', 33397)])
def test_architecture_sizes(arch, expected):
    assert n_params(build_model(arch)) == expected


def test_prosgaitnet_forward_shapes():
    model = build_model(population_bn=True, gradient_reversal=True).eval()
    assert n_params(model, include_domain=True) == 34519
    out = model(torch.randn(3, 100, 16), 'target')
    assert out['event_logits'].shape == (3, 10, 6)
    assert out['features'].shape == (3, 32)


@pytest.mark.parametrize('steps', [20, 30, 50])
def test_horizon_models(steps):
    model = build_model(forecast_steps=steps, population_bn=True, gradient_reversal=True).eval()
    assert model(torch.randn(2, 100, 16), 'target')['event_logits'].shape == (2, steps, 6)


def test_describe_state_dict_roundtrip():
    for kwargs in (dict(), dict(population_bn=True), dict(gradient_reversal=True),
                   dict(population_bn=True, gradient_reversal=True)):
        spec = describe_state_dict(build_model(**kwargs).state_dict())
        assert spec['population_bn'] == kwargs.get('population_bn', False)
        assert spec['gradient_reversal'] == kwargs.get('gradient_reversal', False)
        assert spec['architecture'] == 'cnn_gru_attention' and spec['forecast_steps'] == 10


def test_domain_bn_uses_separate_statistics():
    model = build_model(population_bn=True, gradient_reversal=True)
    x = torch.randn(8, 100, 16) * 3 + 2
    model.train()
    model(x, 'target')
    bn = model.net.stem[1]
    assert not torch.equal(bn.source_mean, bn.target_mean)       # only the target buffers moved
    assert torch.equal(bn.source_mean, torch.zeros_like(bn.source_mean))


def test_gradient_reversal_flips_sign():
    x = torch.ones(3, requires_grad=True)
    ReverseGradientV23.apply(x, 0.1).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.1))


def test_losses():
    logits, targets = torch.zeros(2, 10, 6), torch.full((2, 10, 6), 0.5)
    assert torch.isclose(event_loss(logits, targets), torch.tensor(np.log(2), dtype=torch.float32))
    loss, acc = domain_adversarial_loss(torch.tensor([[5., -5.]]), torch.tensor([[-5., 5.]]))
    assert loss < 1e-3 and acc == 1.0


def test_personalization_changes_only_target_bn():
    model = build_model(population_bn=True, gradient_reversal=True).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rq3_recalibrate_bn(model, np.random.randn(5, 100, 16).astype(np.float32), 'target', 'cpu')
    allowed = _publication_personalization_bn_buffers(model)
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in after if k not in allowed)
    assert any(not torch.equal(before[k], after[k]) for k in allowed)
    assert all(after[k].item() == 5 for k in allowed if k.endswith('target_count'))


def test_resampling_recomputes_norms():
    t = np.array([0., 12., 25., 37., 50.])
    imu = np.random.rand(5, 16)
    trial = resample_to_100hz(t, imu)
    assert np.allclose(np.diff(trial.time_ms), 10)
    assert np.allclose(trial.imu[:, 3], np.linalg.norm(trial.imu[:, :3], axis=1), atol=1e-5)
    assert np.allclose(trial.imu[:, 15], np.linalg.norm(trial.imu[:, 12:15], axis=1), atol=1e-5)


def test_decoder_threshold_and_refractory():
    thresholds = dict(zip(LABEL_COLUMNS, [0.5] * 6))
    decoder = EventDecoder(thresholds)
    block = np.zeros((10, 6))
    block[9, 0] = 0.9                                   # HS at +100 ms
    assert decoder.step(block, 0.0) == [('HS', 100.0, 0.9)]
    block2 = np.zeros((10, 6))
    block2[0, 0] = 0.95                                 # +10 ms after the next issue = 110 ms: inside 100-ms refractory
    assert decoder.step(block2, 100.0) == []
    block2[0, 0] = 0.4                                  # below threshold
    assert decoder.step(block2, 300.0) == []


def test_matching_is_one_to_one():
    pairs, extra, missed = match_event_times(np.array([100., 130., 500.]), np.array([110., 480., 900.]), 50)
    assert len(pairs) == 2 and len(extra) == 1 and len(missed) == 1

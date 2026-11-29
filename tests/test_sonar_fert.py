"""Unit tests for the Sonar-FERT layers (no RT-DETR repo needed)."""

import torch

from uatd.sonar_fert.layers import (
    FMDLKA,
    EdgeGuidedAttention,
    FMDLKAEncoderLayer,
    FrequencyModulation,
    make_laplace,
    render_prediction_map,
)


def n_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_fmd_lka_shape_and_size():
    m = FMDLKA(256)
    x = torch.randn(2, 256, 20, 20)
    assert m(x).shape == x.shape
    # replaces a 256-d nn.MultiheadAttention (263,168 params); paper Table 3: +1.5 M
    mha = 4 * 256 * 256 + 4 * 256
    assert 1.45e6 < n_params(m) - mha < 1.65e6


def test_frequency_modulation_starts_near_identity():
    x = torch.randn(2, 8, 20, 20)
    y = FrequencyModulation(8)(x)
    # mask = sigmoid(3) on every frequency -> output = 0.9526 * input
    assert torch.allclose(y, torch.sigmoid(torch.tensor(3.0)) * x, atol=1e-5)


def test_encoder_layer_keeps_tokens_shape():
    layer = FMDLKAEncoderLayer(256, 1024, 0.0, torch.nn.GELU())
    src = torch.randn(2, 20 * 25, 256)
    assert layer(src, 20, 25).shape == src.shape


def test_ega_shape_and_size():
    ega = EdgeGuidedAttention(256)
    f = torch.randn(2, 256, 40, 40)
    out = ega(f, torch.randn(2, 1, 320, 320), torch.rand(2, 1, 40, 40))
    assert out.shape == f.shape
    # one EGA per decoder layer, 3 layers; paper Table 3: 21.6 M -> 26.94 M (+5.34 M)
    assert 5.2e6 < 3 * n_params(ega) < 5.5e6


def test_laplace_of_constant_is_zero():
    assert make_laplace(torch.ones(1, 1, 16, 16)).abs().max() < 1e-5


def test_prediction_map_paints_boxes():
    boxes = torch.tensor([[[0.25, 0.25, 0.25, 0.25], [0.75, 0.75, 0.1, 0.1]]])
    scores = torch.tensor([[0.9, 0.0]])
    heat = render_prediction_map(boxes, scores, 40, 40)
    assert heat.shape == (1, 1, 40, 40)
    assert heat[0, 0, 10, 10] > 0.8  # inside the scored box
    assert heat[0, 0, 30, 30] < 1e-3  # inside the zero-score box
    assert heat[0, 0, 0, 39] < 1e-3  # background

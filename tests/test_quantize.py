import torch
import torch.nn as nn

from quantscope.quantize import layer_size_bytes, model_size_bytes, quantize, quantize_model


def test_quantize_by_hand():
    # biggest weight is 0.9 and 4 bits goes up to 7, so s = 0.9 / 7
    q, s = quantize(torch.tensor([0.9, 0.4, 0.05, -0.6]), 4)
    assert q.tolist() == [7, 3, 0, -5]
    assert abs(s - 0.9 / 7) < 1e-6


def test_quantize_model_leaves_original_alone():
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    before = model[0].weight.clone()
    quantize_model(model, 2)
    assert torch.equal(model[0].weight, before)


def test_quantize_model_every_layer():
    model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.Flatten(), nn.Linear(8, 4))
    q_model = quantize_model(model, 2)
    assert not torch.equal(q_model[0].weight, model[0].weight)
    assert not torch.equal(q_model[2].weight, model[2].weight)


def test_quantize_model_one_layer():
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    q_model = quantize_model(model, 2, "1")
    assert torch.equal(q_model[0].weight, model[0].weight)
    assert not torch.equal(q_model[1].weight, model[1].weight)


def test_layer_size():
    assert layer_size_bytes(nn.Linear(784, 64), 4) == 25348
    # 72 weights at 4 bits, 8 biases, 1 scale
    assert layer_size_bytes(nn.Conv2d(1, 8, 3), 4) == 36 + 4 * 9
    assert layer_size_bytes(nn.Conv2d(1, 8, 3, bias=False), 4) == 36 + 4


def test_model_size():
    model = nn.Sequential(nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
    assert model_size_bytes(model, 4) == 25712


def test_quantize_all_zeros():
    # used to be 0 / 0
    q, s = quantize(torch.zeros(3), 4)
    assert q.tolist() == [0, 0, 0]
    assert s == 1.0

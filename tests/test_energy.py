import pytest
import torch
import torch.nn as nn

from quantscope.chips import CHIPS
from quantscope.energy import (
    layer_bytes_moved,
    layer_energy,
    layer_macs,
    layer_shapes,
    layer_time,
)

def test_bytes_conv():
    layer = nn.Conv2d(1, 8, 3)
    assert layer_bytes_moved(layer, 4, 784, 5408) == 24840
 

def test_bytes_conv_no_bias():
    layer = nn.Conv2d(1, 8, 3, bias=False)
    assert layer_bytes_moved(layer, 4, 784, 5408) == 24808

def test_macs_linear():
    layer = nn.Linear(784, 64)
    assert layer_macs(layer, 64) == 50176


def test_macs_conv():
    layer = nn.Conv2d(1, 8, 3)
    assert layer_macs(layer, 5408) == 48672


def test_bytes_linear():
    layer = nn.Linear(784, 64)
    assert layer_bytes_moved(layer, 32, 784, 64) == 204356
    assert layer_bytes_moved(layer, 4, 784, 64) == 28740


def test_bytes_round_up():
    # 6 weights at 3 bits is 2.25 bytes, has to round up to 3
    layer = nn.Linear(3, 2)
    assert layer_bytes_moved(layer, 3, 3, 2) == 3 + 4 * (3 + 2 + 2 + 1)


def test_layer_shapes():
    model = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.Flatten(), nn.Linear(5408, 10))
    x = torch.zeros(1, 1, 28, 28)
    # the relu and flatten should be skipped
    assert layer_shapes(model, x) == {"0": (784, 5408), "3": (5408, 10)}


def test_layer_shapes_removes_hooks():
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
    layer_shapes(model, torch.zeros(1, 4))
    assert all(len(layer._forward_hooks) == 0 for layer in model)


def test_energy_only_bytes_shrink():
    layer = nn.Linear(784, 64)
    mac32, bytes32 = layer_energy(layer, 32, 784, 64, CHIPS["esp32"])
    mac4, bytes4 = layer_energy(layer, 4, 784, 64, CHIPS["esp32"])
    assert mac32 == mac4  # macs stay fp32
    assert mac32 == pytest.approx(50176 * 4.6e-12)
    assert bytes32 == pytest.approx(204356 * 2.5e-12)
    assert bytes4 == pytest.approx(28740 * 2.5e-12)


def test_time_esp32_doesnt_change():
    # compute-bound, so fewer bits doesn't help
    layer = nn.Linear(784, 64)
    t32 = layer_time(layer, 32, 784, 64, CHIPS["esp32"])
    t4 = layer_time(layer, 4, 784, 64, CHIPS["esp32"])
    assert t32 == t4 == pytest.approx(50176 / 5.9e7)


def test_time_h100_drops():
    # memory-bound, so time follows the bytes
    layer = nn.Linear(784, 64)
    t32 = layer_time(layer, 32, 784, 64, CHIPS["h100"])
    t4 = layer_time(layer, 4, 784, 64, CHIPS["h100"])
    assert t32 == pytest.approx(204356 / 3.35e12)
    assert t4 == pytest.approx(28740 / 3.35e12)

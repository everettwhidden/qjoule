import copy
import warnings

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from quantscope.analyze import analyze
from quantscope.chips import CHIPS


def fake_loader():
    # random images, accuracy doesn't matter here
    images = torch.rand(16, 1, 8, 8)
    labels = torch.randint(0, 10, (16,))
    return DataLoader(TensorDataset(images, labels), batch_size=8)


def model_with_batchnorm():
    return nn.Sequential(nn.Conv2d(1, 2, 3), nn.BatchNorm2d(2), nn.ReLU(), nn.Flatten(), nn.Linear(72, 10))


def test_warns_about_unsupported_layers():
    with pytest.warns(UserWarning, match="BatchNorm2d"):
        r = analyze(model_with_batchnorm(), fake_loader(), [4], CHIPS["esp32"])
    assert list(r.energy) == ["0", "4"]  # conv and linear still get analyzed


def test_no_warning_when_everything_is_supported():
    model = nn.Sequential(nn.Conv2d(1, 2, 3), nn.ReLU(), nn.Flatten(), nn.Linear(72, 10))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        analyze(model, fake_loader(), [4], CHIPS["esp32"])


@pytest.mark.filterwarnings("ignore:QuantScope skipped")
def test_leaves_the_original_model_alone():
    model = model_with_batchnorm()
    before = copy.deepcopy(model.state_dict())
    analyze(model, fake_loader(), [4])
    assert model.training
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key])


def test_no_chip():
    model = nn.Sequential(nn.Flatten(), nn.Linear(64, 10))
    r = analyze(model, fake_loader(), [8, 4])
    assert r.joules is None
    assert r.times is None


def test_missing_chip_keys():
    model = nn.Sequential(nn.Flatten(), nn.Linear(64, 10))
    with pytest.raises(ValueError, match="pj_per_byte"):
        analyze(model, fake_loader(), [4], {"macs_per_s": 1e9, "bytes_per_s": 1e9, "pj_per_mac_fp32": 4.6})
    with pytest.raises(ValueError):
        analyze(model, fake_loader(), [4], {})


@pytest.mark.parametrize("name", list(CHIPS))
def test_built_in_chips_work(name):
    model = nn.Sequential(nn.Flatten(), nn.Linear(64, 10))
    analyze(model, fake_loader(), [4], CHIPS[name])


def test_plots_make_their_folder(tmp_path):
    model = nn.Sequential(nn.Flatten(), nn.Linear(64, 10))
    r = analyze(model, fake_loader(), [8, 4], CHIPS["esp32"])
    folder = tmp_path / "new" / "results"
    r.plot_accuracy(folder / "accuracy.png")
    r.plot_size(folder / "size.png")
    r.plot_energy(folder / "energy.png")
    assert len(list(folder.glob("*.png"))) == 3

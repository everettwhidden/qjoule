import sys

import torch
from torch.utils.data import DataLoader

from data import get_data
from model import MLP, CNN
from quantscope.analyze import analyze
from quantscope.chips import CHIPS

models = {
    "mlp": MLP(784, 64, 10),
    "cnn": CNN(),
}

name = sys.argv[1]  # "mlp" or "cnn"
model = models[name]
model.load_state_dict(torch.load(f"results/{name}.pt"))

train_data, test_data = get_data()
test_loader = DataLoader(test_data, batch_size=64)

for chip in ["esp32", "h100"]:
    print(f"\n===== {name} on {chip} =====")
    r = analyze(model, test_loader, [8, 6, 4, 3, 2], CHIPS[chip])
    r.summary()
    r.plot_energy(f"results/{name}_{chip}_energy.png")


r.plot_accuracy(f"results/{name}_accuracy.png")
r.plot_size(f"results/{name}_size.png")
import torch
import sys
weights = torch.load("results/mlp.pt")
sys.path.append("examples")
from data import get_data
from model import MLP

model = MLP(784, 64, 10)
model.load_state_dict(weights)

train_data, test_data = get_data()
image, label = test_data[0]
output = model(image.unsqueeze(0))

def export_weights(name, weights):
    vals = []
    for v in weights.flatten().tolist():
        v = f"{v}f"
        vals.append(v)
    len_vals = len(vals)
    vals = ", ".join(vals)

    return f"const float {name}[{len_vals}] = {{{vals}}};"

with open("firmware/weights.h", "w") as f:
    f.write("#pragma once\n")
    f.write(f"{export_weights("W1", weights["fc1.weight"])}\n")
    f.write(f"{export_weights("b1", weights["fc1.bias"])}\n")
    f.write(f"{export_weights("W2", weights["fc2.weight"])}\n")
    f.write(f"{export_weights("b2", weights["fc2.bias"])}\n")
    f.write(f"{export_weights("test_x", image)}\n")
    f.write(f"{export_weights("test_y", output)}\n")

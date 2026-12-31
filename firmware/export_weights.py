import torch
import sys
weights = torch.load("results/mlp.pt")
sys.path.append("examples")
from data import get_data
from model import MLP  # type: ignore
from qjoule.quantize import quantize, quantize_model

model = MLP(784, 64, 10)
model.load_state_dict(weights)

train_data, test_data = get_data()
image, label = test_data[0]
output = model(image.unsqueeze(0))

bit4 = 4
q_model = quantize_model(model, bit4)
q_output = q_model(image.unsqueeze(0))

# for W1 and W2
def export_4bit(name, weights):
    vals = []
    q, scale = quantize(weights, bit4)
    q = q.flatten().tolist()
    q_packed = pack_weights(q)
    for value in q_packed:
        vals.append(str(value))
    len_vals = len(vals)
    vals = ", ".join(vals)

    return f"const uint8_t {name}[{len_vals}] = {{{vals}}};\nconst float {name}_s = {scale};"

# for everything else 
def export_weights(name, weights):
    vals = []
    for v in weights.flatten().tolist():
        v = f"{v}f"
        vals.append(v)
    len_vals = len(vals)
    vals = ", ".join(vals)

    return f"const float {name}[{len_vals}] = {{{vals}}};"

def pack_weights(weights):
    packed_8bit = []
    if len(weights) % 2 != 0:
        weights.append(0)
    for i in range(0, len(weights) - 1, 2):
        if weights[i] < 0:
            weights[i] += 16
        if weights[i+1] < 0:
            weights[i+1] += 16
        packed_8bit.append((weights[i] * 16) + weights[i+1])
    return packed_8bit

if __name__ == "__main__":
    with open("firmware/esp32/weights.h", "w") as f:
        f.write("#pragma once\n")
        f.write("#include <cstdint>\n")

        # shared
        f.write(f"{export_weights("b1", weights["fc1.bias"])}\n")
        f.write(f"{export_weights("b2", weights["fc2.bias"])}\n")
        f.write(f"{export_weights("test_x", image)}\n")

        # float version
        f.write(f"{export_weights("W1", weights["fc1.weight"])}\n")
        f.write(f"{export_weights("W2", weights["fc2.weight"])}\n")
        f.write(f"{export_weights("test_y", output)}\n")

        # 4 bit version
        f.write(f"{export_4bit("W1_4bit", weights["fc1.weight"])}\n")
        f.write(f"{export_4bit("W2_4bit", weights["fc2.weight"])}\n")
        f.write(f"{export_weights("test_y_4bit", q_output)}\n")

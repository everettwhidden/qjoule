import torch

def export_weights(name, key, params):
    params = torch.load(params)
    vals = []
    for v in params[key].flatten().tolist():
        v = f"{v}f"
        vals.append(v)
    len_vals = len(vals)
    vals = ", ".join(vals)

    return f"const float {name}[{len_vals}] = {{{vals}}};"

with open("firmware/weights.h", "w") as f:
    f.write("#pragma once\n")
    f.write(f"{export_weights("W1", "fc1.weight", "results/mlp.pt")}\n")
    f.write(f"{export_weights("b1", "fc1.bias", "results/mlp.pt")}\n")
    f.write(f"{export_weights("W2", "fc2.weight", "results/mlp.pt")}\n")
    f.write(f"{export_weights("b2", "fc2.bias", "results/mlp.pt")}\n")
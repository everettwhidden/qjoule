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

if __name__ == "__main__":
    export_weights("b1", "fc1.bias", "results/mlp.pt")
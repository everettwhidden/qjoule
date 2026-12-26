import torch

from model import CNN
from quantscope.energy import layer_shapes, layer_macs, layer_bytes_moved

model = CNN()
x = torch.zeros(1, 1, 28, 28)  # one blank image

print("output shape:", tuple(model(x).shape))  # should be (1, 10)

# name: (inputs, outputs, MACs), worked out by hand
expected = {
    "conv1": (784, 5408, 48672),
    "conv2": (1352, 1936, 139392),
    "fc": (400, 10, 4000),
}

shapes = layer_shapes(model, x)
layers = dict(model.named_modules())

for name, (n_in, n_out) in shapes.items():
    macs = layer_macs(layers[name], n_out)
    b32 = layer_bytes_moved(layers[name], 32, n_in, n_out)
    b4 = layer_bytes_moved(layers[name], 4, n_in, n_out)
    ok = "ok" if expected.get(name) == (n_in, n_out, macs) else "MISMATCH"
    print(f"{name:<6} in {n_in:>5,}  out {n_out:>5,}  MACs {macs:>8,}  bytes 32-bit {b32:>7,}  4-bit {b4:>7,}  {ok}")

if list(shapes) != list(expected):
    print("layers don't match, got", list(shapes), "expected", list(expected))

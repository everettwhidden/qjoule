import torch
from firmware.export_weights import pack_weights, export_4bit

print(pack_weights([3, 5, -2, 7]))

print(export_4bit("test", torch.tensor([3.0, 5.0, -2.0, 7.0])))
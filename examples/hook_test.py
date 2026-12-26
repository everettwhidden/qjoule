import torch
import torch.nn as nn

conv = nn.Conv2d(1, 8, 3)

def hook(layer, input, output):
    print(input[0].numel(), output.numel())

handle = conv.register_forward_hook(hook)
conv(torch.zeros(1, 1, 28, 28))  # one blank image
handle.remove()
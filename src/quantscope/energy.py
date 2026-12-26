import torch.nn as nn
import math 

def layer_macs(layer, n_out):
    if isinstance(layer, (nn.Linear, nn.Conv2d)):
        return n_out * (layer.weight.numel()//layer.weight.shape[0])

def layer_bytes_moved(layer, bits, n_in, n_out):
    if layer.bias is None:
        biases = 0
    else:
        biases = layer.bias.numel() 
    return math.ceil(layer.weight.numel() * bits/8) + 4*(n_in + n_out + biases + 1)

def layer_intensity(layer, bits, n_in, n_out):
    return layer_macs(layer, n_out) / layer_bytes_moved(layer, bits, n_in, n_out)

def bound(layer, bits, n_in, n_out, chip):
    ridge = chip["macs_per_s"] / chip["bytes_per_s"]
    if layer_intensity(layer, bits, n_in, n_out) < ridge:
        return "memory"
    return "compute"

# v0 : only weeights are quantized, MACs stay fp32
def layer_energy(layer, bits, n_in, n_out, chip):
    pj_per_mac = chip["pj_per_mac_fp32"] 
    mac_pj = layer_macs(layer, n_out) * pj_per_mac 
    bytes_pj = layer_bytes_moved(layer, bits, n_in, n_out) * chip["pj_per_byte"]
    return (mac_pj * 1e-12, bytes_pj * 1e-12) # picojoules to joules

def layer_time(layer, bits, n_in, n_out, chip):
    macs = layer_macs(layer, n_out)
    n_bytes = layer_bytes_moved(layer, bits, n_in, n_out)
    math_speed = chip["macs_per_s"]
    mem_speed = chip["bytes_per_s"]
    math_time = macs / math_speed
    mem_time = n_bytes / mem_speed
    return max(mem_time, math_time)


def layer_shapes(model, x):
    shapes = {}
    handles = []
    def make_hook(name):
        def hook(layer, input, output):
            shapes[name] = input[0].numel(), output.numel()
        return hook
    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            handle = layer.register_forward_hook(make_hook(name))
            handles.append(handle)
    model(x)
    for handle in handles:
        handle.remove()
    return shapes

    
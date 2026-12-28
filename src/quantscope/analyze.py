import matplotlib.pyplot as plt
import torch.nn as nn
import warnings
import copy
from pathlib import Path
from .quantize import quantize_model, model_size_bytes, layer_sensitivity
from .eval import evaluate
from .energy import layer_macs, layer_bytes_moved, layer_intensity, layer_energy, layer_time, layer_shapes

CHIP_KEYS = ["macs_per_s", "bytes_per_s", "pj_per_mac_fp32", "pj_per_byte"]

def save_plot(fig, path):
    # make the folder if it isn't there yet
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)

class AnalysisResult():
    def __init__(self, baseline, sweep, layers, baseline_bytes, energy, joules, times, chip=None):
        self.baseline = baseline
        self.sweep = sweep
        self.layers = layers
        self.baseline_bytes = baseline_bytes
        self.energy = energy
        self.joules = joules
        self.times = times
        self.chip = chip
        
    def summary(self):
        bits_list = sorted(self.sweep.keys(), reverse=True)

        print("Quantscope analysis")
        base = f"baseline (float32): {self.baseline*100:.2f}%"
        base += f"   {self.baseline_bytes:,} B"
        print(base)
        print()

        # full model at each bit width
        print("Full model")
        print(f"{'bits':>4} {'accuracy':>10} {'size':>10} {'smaller':>8}")
        for b in bits_list:
            acc, size = self.sweep[b]
            line = f"{b:>4} {acc*100:>9.2f}% {size:>8,} B"
            if hasattr(self, "baseline_bytes"):
                line += f" {self.baseline_bytes / size:>7.1f}x"
            print(line)
        print()

        # one layer quantized at a time
        print("Per layer (only that layer quantized)")
        header = f"{'layer':<8}" + "".join(f"{b:>9}" for b in bits_list)
        print(header)
        for name, results in self.layers.items():
            row = f"{name:<8}"
            for b in bits_list:
                acc, _ = results[b]
                row += f"{acc*100:>8.2f}%"
            print(row)

                
        bits_list = sorted(self.sweep.keys(), reverse=True)
        print("\nEnergy inputs (per image, bytes moved per bit width)")
        header = f"{'layer':<8}{'MACs':>10}" + "".join(f"{f'{b}-bit':>10}" for b in bits_list)
        print(header)
        for name, by_bits in self.energy.items():
            macs = by_bits[bits_list[0]][0]  # same at every bit width
            row = f"{name:<8}{macs:>10,}"
            for b in bits_list:
                row += f"{by_bits[b][1]:>10,}"
            print(row)

        # arithmetic intensity (MACs per byte moved)
        print("\nArithmetic intensity (MACs per byte)")
        header = f"{'layer':<8}" + "".join(f"{f'{b}-bit':>10}" for b in bits_list)
        print(header)
        for name, by_bits in self.energy.items():
            row = f"{name:<8}"
            for b in bits_list:
                row += f"{by_bits[b][2]:>10.2f}"
            print(row)

        # memory- vs compute-bound, only if a chip was given
        chip = getattr(self, "chip", None)
        if chip is not None:
            ridge = chip["macs_per_s"] / chip["bytes_per_s"]
            print(f"\nBound on chip (ridge = {ridge:.2f} MACs/byte)")
            print(header)
            for name, by_bits in self.energy.items():
                row = f"{name:<8}"
                for b in bits_list:
                    row += f"{'memory' if by_bits[b][2] < ridge else 'compute':>10}"
                print(row)

        # energy per layer, needs a chip with energy fields
        chip = getattr(self, "chip", None)
        if chip is not None and "pj_per_byte" in chip:
            bits = sorted(next(iter(self.joules.values())).keys(), reverse=True)

            print("\nEnergy per forward pass (nJ)")
            header = f"{'layer':<10}" + "".join(f"{str(b) + '-bit':>12}" for b in bits)
            print(header)
            print("-" * len(header))

            totals = {b: 0.0 for b in bits}
            for name, by_bits in self.energy.items():
                row = f"{name:<10}"
                for b in bits:
                    e_nj = sum(self.joules[name][b]) * 1e9  # joules to nJ
                    totals[b] += e_nj
                    row += f"{e_nj:>12.2f}"
                print(row)

            print("-" * len(header))
            print(f"{'total':<10}" + "".join(f"{totals[b]:>12.2f}" for b in bits))
        
        
        # estimated time per layer, needs a chip
        if self.times is not None:
            bits = sorted(next(iter(self.times.values())).keys(), reverse=True)

            print("\nEstimated time per forward pass (us, best case)")
            header = f"{'layer':<10}" + "".join(f"{str(b) + '-bit':>12}" for b in bits)
            print(header)
            print("-" * len(header))

            totals = {b: 0.0 for b in bits}
            for name, by_bits in self.times.items():
                row = f"{name:<10}"
                for b in bits:
                    t_us = by_bits[b] * 1e6  # seconds to us
                    totals[b] += t_us
                    row += f"{t_us:>12.4f}"
                print(row)

            print("-" * len(header))
            print(f"{'total':<10}" + "".join(f"{totals[b]:>12.4f}" for b in bits))

    def plot_accuracy(self, path="results/accuracy_vs_bits.png"):
        bits = sorted(self.sweep.keys(), reverse=True)
        full_acc = [self.sweep[b][0] * 100 for b in bits]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        for ax in (ax1, ax2):    
            ax.plot(bits, full_acc, marker="o", label="full model")
            for name, results in self.layers.items():
                y_list = [results[b][0] * 100 for b in bits]
                ax.plot(bits, y_list, marker="o", label=f"{name} only") 
            ax.axhline(self.baseline * 100, linestyle="--", label="float32")
            ax.set_xlabel("bits")
            ax.set_ylabel("accuracy (%)")
            ax.invert_xaxis()

        # zoom in on the area just under the baseline
        base = self.baseline * 100
        ax2.set_ylim(base - 10, base + 1)
        ax1.set_title("full range")
        ax2.set_title("zoomed")
        ax1.legend()
        ax2.legend()
        fig.tight_layout()
        save_plot(fig, path)
        plt.close(fig)

    def plot_size(self, path="results/size.png"):
        bits = sorted(self.sweep.keys(), reverse=True)
        sizes_kb = [self.sweep[b][1]/1000 for b in bits]

        fig, ax = plt.subplots(figsize = (6, 4))
        ax.plot(bits, sizes_kb, marker="o", label="full_model")
        ax.axhline(self.baseline_bytes/1000, linestyle="--", label="float32")
        ax.set_xlabel("bits")
        ax.set_ylabel("size (KB)")
        ax.set_title("bits vs bytes")
        ax.legend()
        fig.tight_layout()
        save_plot(fig, path)
        plt.close(fig)

    def plot_energy(self, path="results/energy.png"):
        if self.joules is None:
            raise ValueError("plot_energy needs a chip, pass one to analyze()")

        bits = sorted(next(iter(self.joules.values())).keys(), reverse=True)

        # total over all layers at each bit width, joules to nJ
        mac_nj = []
        byte_nj = []
        for b in bits:
            mac_nj.append(sum(by_bits[b][0] for by_bits in self.joules.values()) * 1e9)
            byte_nj.append(sum(by_bits[b][1] for by_bits in self.joules.values()) * 1e9)

        labels = [str(b) for b in bits]  # strings keep the bars evenly spaced
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(labels, mac_nj, label="MACs")
        ax.bar(labels, byte_nj, bottom=mac_nj, label="moving bytes")
        ax.set_xlabel("bits per weight")
        ax.set_ylabel("energy per image (nJ)")
        ax.set_title("estimated energy vs bits (unvalidated)")
        ax.legend()
        fig.tight_layout()
        save_plot(fig, path)
        plt.close(fig)




def analyze(model, loader, bits, chip=None):
    if chip is not None:
        missing = [k for k in CHIP_KEYS if k not in chip.keys()]
        if missing:
            raise ValueError(f"your chip is missing the following keys: {missing}")
    model = copy.deepcopy(model).eval()
    baseline = evaluate(model, loader)
    sweep = {}  # entire model gets quantized
    energy = {}
    warning_layers = []
    if chip is not None:
        joules = {}
        times = {}
        bits_32 = [32] + bits if 32 not in bits else bits
    else:
        joules = None
        times = None
    for bit in bits:
        q_model = quantize_model(model, bit)
        sweep[bit] = evaluate(q_model, loader), model_size_bytes(q_model, bit)  # acc, bytes
    layers = layer_sensitivity(model, loader, bits)
    baseline_bytes = sum(p.numel() for p in model.parameters()) * 4
    images, _ = next(iter(loader))
    shapes = layer_shapes(model, images[:1])  # one image, so counts are per image
    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            n_in, n_out = shapes[name]
            energy[name] = {}
            for bit in bits:
                energy[name][bit] = (layer_macs(layer, n_out), layer_bytes_moved(layer, bit, n_in, n_out), layer_intensity(layer, bit, n_in, n_out))
            if joules is not None:
                joules[name] = {}
                times[name] = {}
                for bit in bits_32:
                    joules[name][bit] = layer_energy(layer, bit, n_in, n_out, chip)
                    times[name][bit] = layer_time(layer, bit, n_in, n_out, chip)
        elif list(layer.parameters(recurse=False)):
            warning_layers.append((name, type(layer).__name__))
        
    if warning_layers:
        skipped = ", ".join(f"{name} ({kind})" for name, kind in warning_layers)
        warnings.warn(f"QuantScope skipped layers it doesn't support: {skipped}. The totals don't include them.")

    return AnalysisResult(baseline, sweep, layers, baseline_bytes, energy, joules, times, chip)
    

    
        



# qjoule

qjoule is an open source tool that analyzes the per-layer effect of quantization on neural networks. It measures how quantization affects accuracy and calculates size and data movement. Additionally, it estimates energy and time per chip for each layer. As of now, it only supports nn.Linear and nn.Conv2d layers, and has yet to have its calculations tested against real hardware.

## Why

A common interpretation of quantization is that it is an easy solution to AI energy usage: one could lower the accuracy slightly, and in exchange, use fewer bits and less energy. However, this is not always the case. Real hardware costs depend on how much data is being moved between memory and the chip, whether the chip can compute with less precision, and whether a layer is limited by memory or math. qjoule aims to answer a relevant question: does quantization actually reduce energy costs, or does it just look smaller on paper?

## What it does now

- Sweeps bit widths (8, 6, 4, 3, 2) and reports accuracy and packed model size for the whole model
- Quantizes one layer at a time to show which layers are sensitive at which bit widths
- Calculates per-layer MACs and bytes moved (weights, inputs, bias, outputs, scale) at each bit width
- Plots accuracy and model size vs. bit width
- Estimates per-layer energy in joules using energy of each MAC and byte moved
- Estimates time per forward pass
- Estimates whether layer is memory bound (bytes moved) or compute bound (MACs)

Currently supports `nn.Linear` and `nn.Conv2d` layers with symmetric per-tensor weight quantization.

## Quickstart

```bash
pip install qjoule
```

To run the examples, get the repo instead:

```bash
git clone https://github.com/everettwhidden/qjoule.git
cd qjoule
python -m venv .venv && source .venv/bin/activate
pip install -e ".[examples]"
```

Train the example MNIST model and run the analysis (from the repo root):

```bash
python examples/train.py          # saves results/mlp.pt
python examples/train_cnn.py      # saves results/cnn.pt
python examples/check_analyze.py mlp # prints tables, saves plots to results/
python examples/check_analyze.py cnn
```

Using it on your own model:

```python
from qjoule.analyze import analyze
from qjoule.chips import CHIPS

r = analyze(model, test_loader, bits=[8, 6, 4, 3, 2], chip = CHIPS["esp32"])
r.summary()        # accuracy, size, MACs, bytes moved
r.plot_accuracy()
r.plot_size()
r.plot_energy()
```

Using your own chip (a chip is just a dict with these four numbers):

```python
my_chip = {
    "macs_per_s": 1e9,        # fp32 multiply-adds per second
    "bytes_per_s": 2e9,       # memory bandwidth
    "pj_per_mac_fp32": 4.6,   # picojoules per fp32 multiply-add
    "pj_per_byte": 10,        # picojoules per byte moved
}

r = analyze(model, test_loader, bits=[8, 4], chip=my_chip)
```

The numbers above are made up. Spec sheets usually list FLOPS, and one MAC is 2 FLOPs, so divide by 2. See `src/qjoule/chips.py` for the built-in chips and where their numbers come from.

## Results (MNIST MLP)

Model: 784 → 64 → 10 MLP, 50,890 parameters, 96.51% test accuracy at float32.

**Accuracy (%) by bit width**

| Quantized | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---|---|---|---|---|
| All layers | 96.52 | 96.33 | 95.73 | 91.48 | 6.39 |
| fc1 only | 96.53 | 96.48 | 96.16 | 95.55 | 8.85 |
| fc2 only | 96.49 | 96.48 | 96.16 | 93.15 | 33.04 |

**Packed model size**

| float32 | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---|---|---|---|---|
| 203,560 B | 51,120 B | 38,416 B | 25,712 B | 19,360 B | 13,008 B |

**MACs and bytes moved per inference (calculated)**

| Layer | MACs | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---|---|---|---|---|---|
| fc1 | 50,176 | 53,828 | 41,284 | 28,740 | 22,468 | 16,196 |
| fc2 | 640 | 980 | 820 | 660 | 580 | 500 |

![Accuracy vs. bit width](https://raw.githubusercontent.com/everettwhidden/qjoule/main/docs/accuracy_vs_bits.png)
![Model size vs. bit width](https://raw.githubusercontent.com/everettwhidden/qjoule/main/docs/size.png)

## Results (MNIST CNN)

Model: conv 1 → 8 (3x3), max pool, conv 8 → 16 (3x3), max pool, linear 400 → 10. 5,258 parameters, 98.25% test accuracy at float32.

**Accuracy (%) by bit width**

| Quantized | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---|---|---|---|---|
| All layers | 98.26 | 98.25 | 98.10 | 93.20 | 32.31 |
| conv1 only | 98.25 | 98.29 | 98.31 | 98.22 | 97.94 |
| conv2 only | 98.26 | 98.27 | 98.18 | 97.86 | 49.41 |
| fc only | 98.27 | 98.23 | 98.19 | 96.02 | 55.69 |

**Packed model size**

| float32 | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---|---|---|---|---|
| 21,032 B | 5,372 B | 4,066 B | 2,760 B | 2,107 B | 1,454 B |

**MACs and bytes moved per inference (calculated)**

| Layer | MACs | 8-bit | 6-bit | 4-bit | 3-bit | 2-bit |
|---|---|---|---|---|---|---|
| conv1 | 48,672 | 24,876 | 24,858 | 24,840 | 24,831 | 24,822 |
| conv2 | 139,392 | 14,372 | 14,084 | 13,796 | 13,652 | 13,508 |
| fc | 4,000 | 5,684 | 4,684 | 3,684 | 3,184 | 2,684 |

## Findings

**MLP vs. CNN**

On MNIST, the CNN has a better initial accuracy than the MLP. When quantized from 32-bit to 4-bit, the CNN experiences a smaller accuracy drop. 4-bit shrinks both models' size by about the same amount, but I estimate that the MLP saves more energy on both the ESP32 and NVIDIA H100 (2.4x vs. 1.05x less, 5.8x vs. 1.26x less). 

| float32 → 4-bit (estimated) | MLP | CNN |
|---|---|---|
| Accuracy | 96.51% → 95.73% | 98.25% → 98.10% |
| Model size | 7.9x smaller | 7.6x smaller |
| Bytes moved | 7.0x less | 1.4x less |
| ESP32 energy | 2.4x less | 1.05x less |
| ESP32 time | no change | no change |
| H100 energy | 5.8x less | 1.26x less |
| H100 time | 7.0x less | 1.4x less |

As quantization only shrinks weights, inputs and outputs stay float32. In the MLP, since there are unique weights for each connection, the majority of the model's movement is weights (weights are ~98% at 32-bit) and quantization has a noticeable effect. However, since the CNN reuses weights for its MACs, most of the movement is of the inputs and outputs, so quantization has a smaller effect. Therefore, the CNN's bytes moved only drop about 30%, compared to about 86% for the MLP. I estimate this cuts the CNN's energy by about 21% on the H100, but only about 4% on the ESP32. The ESP32 saves less because most of the CNN's energy is from MACs (85% at 32-bit), and those stay float32, so quantizing weights doesn't make them any cheaper. 



Estimated energy per image. Blue is MACs, orange is moving bytes. Each plot has its own scale.

| | ESP32 | H100 |
|---|---|---|
| MLP | ![MLP energy on ESP32](https://raw.githubusercontent.com/everettwhidden/qjoule/main/docs/mlp_esp32_energy.png) | ![MLP energy on H100](https://raw.githubusercontent.com/everettwhidden/qjoule/main/docs/mlp_h100_energy.png) |
| CNN | ![CNN energy on ESP32](https://raw.githubusercontent.com/everettwhidden/qjoule/main/docs/cnn_esp32_energy.png) | ![CNN energy on H100](https://raw.githubusercontent.com/everettwhidden/qjoule/main/docs/cnn_h100_energy.png) |

**Weakest layer depends on bit width**

At 3-bit, MLP's fc2 performs worse than fc1 (93.15% vs. 95.55%). However, at 2-bit, fc1 is outperformed by fc2 (8.85% vs. 33.04%). For the CNN at 3-bit, the weakest layer is fc (96.02%), performing worse than conv2 (97.86%). Similarly to the MLP, performance has a switch at 2-bit with fc outperforming conv2 (55.69% vs. 49.41%).

**Sweet spot**

When bit width drops from 8 to 4, the MLP has a <1% accuracy drop (96.52% -> 95.73%). Afterwards, from 4-bit through 2-bit, there is a relatively noticeable accuracy drop (95.73% -> 91.48% -> 6.39%)

**Bytes moved**

From 8-bit to 2-bit, MLP fc2's bytes moved only drop ~2x (980 B -> 500 B). This is because fc2's inputs/outputs stay float32 and full size. 

**Quantizing MNIST MLP on ESP32 vs. NVIDIA H100**

When analyzing layer time, I estimate that the ESP32's time per layer remains the same for every number of bits, while the H100 sees a 7x speed up from 32-bit to 4-bit. When analyzing layer energy, I estimate that while the model being quantized to 4-bit weights  cuts energy costs in both chips, the H100 experiences a greater amount saved (ESP32 - 2.4x, H100 - 5.8x) from 32-bit to 4-bit. On the ESP32, 4-bit doesn't cut any time but uses less energy.

On the ESP32, the MACs slow its speed, rather than the bytes from weights being loaded from memory to do the math. In contrast, the H100's slowness stems from its memory speed. Quantization does not affect the speed of the MACs (compute), but the amount of bits and therefore the amount of bytes (memory). 

The ESP32's layer intensity (macs/bytes moved = ~3 to 0.2, same for H100) is greater than its ridge value (~0.13), so quantization does not have an effect on speed. For the H100, its layer intensity is less than its ridge value (10), so quantization improves the model's speed per layer. 

The H100's bigger energy savings are because bytes account for a bigger share of the H100's energy than the ESP32's (97% vs. 69% at 32-bit).


## How the estimates work

For each layer:

```
energy = MACs * energy per MAC + bytes moved * energy per byte
time   = max(MACs / MACs per second, bytes moved / bytes per second)
```

A layer is compute-bound if its MACs per byte is above the chip's ridge (MACs per second / bytes per second), and memory-bound if it's below. Time is a best case, since it uses peak or benchmark speeds.

| | ESP32 (LX6, one core) | H100 SXM | Source |
|---|---|---|---|
| MACs per second | 5.9e7 | 3.35e13 | [ESP-DSP benchmarks](https://docs.espressif.com/projects/esp-dsp/en/latest/esp32/esp-dsp-benchmarks.html), [NVIDIA](https://www.nvidia.com/en-us/data-center/h100/) |
| Bytes per second | 4.7e8 (lower bound) | 3.35e12 | same as above |
| Energy per MAC (fp32) | 4.6 pJ | 4.6 pJ | [Horowitz, ISSCC 2014](https://doi.org/10.1109/ISSCC.2014.6757323), 45 nm |
| Energy per byte | 2.5 pJ | 31.2 pJ | Horowitz (on-chip SRAM), [O'Connor et al., MICRO 2017](https://doi.org/10.1145/3123939.3124545) (HBM2) |

Every MAC is charged at the fp32 cost, since only weights are quantized.

## Limitations

- Only weights are quantized; activations stay float32
- Only `nn.Linear` and `nn.Conv2d` layers are supported so far
- Sizes, MACs, bytes moved, energy, and time are calculated from formulas, not measured on hardware
- Tested on two models (MNIST MLP and CNN)
- Unpacking low-bit weights isn't counted
- Both models would fit in an H100's cache, so real numbers would differ
- The MAC energy is a 45 nm estimate, used for both chips
- The energy estimate does not yet include the power the chip uses from being on while the model runs. Real energy use will be higher than the estimate, and real savings from quantization could be much smaller.


## Roadmap

- [x] Roofline: classify each layer as memory-bound or compute-bound
- [x] v0 energy estimate from MACs and bytes moved using published energy-per-operation figures (unvalidated)
- [ ] Validate estimates against measurements on an ESP32 + INA219 and a GPU
- [x] Support conv layers
- [ ] Test on more models
- [ ] Demo page

## Related work

- [AIMET](https://github.com/quic/aimet) (Qualcomm): per-layer quantization sensitivity and automatic compression
- [ExecuTorch](https://github.com/pytorch/executorch) (PyTorch): deploying quantized models to edge devices

qjoule focuses on a different question: whether quantization actually reduces energy on a given chip, and why not when it doesn't.

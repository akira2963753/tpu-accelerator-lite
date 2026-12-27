# TPU-Lite

TPU-Lite is a 32 × 32 weight-stationary systolic array accelerator [1], [5] that computes with reduced-precision operands. Each 8-bit weight is stored as a 5-bit code, so every processing element needs only a 5 × 5 multiplier.

This repository covers the whole flow: RTL, a Python compiler and bit-true model, verification, synthesis, and place and route in a 16 nm FinFET process, up to a final layout with clean timing and DRC at 1 GHz.

<div align="center">

| Item | Value |
|:---:|:---:|
| Array | 32 × 32, weight stationary |
| Weight | 8-bit input, stored as a 5-bit code |
| Activation | 4-bit payload, 5-bit operand |
| On-chip memory | 160 KB weight memory, 256 KB unified buffer |
| Peak throughput | 1,024 MAC/cycle, 1.024 TMAC/s at 1 GHz |
| Technology | TSMC ADFP 16 nm FinFET |
| Clock | 1 GHz, slow corner 0.72 V, 125 °C |
| Die | 1.82 mm × 1.82 mm, flip chip |

</div>

## Architecture

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figure/tpu_arch_dark.svg">
  <img src="figure/tpu_arch.svg" alt="TPU-Lite architecture: host interface, I/O bridge, unified buffer, WPU, weight memory, data setup, 32 x 32 systolic array, accumulator, ReLU and requantization, and system controller">
</picture>
</div>

The left side is the full datapath. The right side shows the inside of the WPU, the RPE, and the accumulator. The array is drawn with 4 × 4 RPEs for readability.

<div align="center">

| Block | RTL | Function |
|:---:|:---:|---|
| I/O Bridge | `TPU_IO_BRIDGE.sv` | Packs the 8-bit host bus into commands (512-bit), weights (256-bit), and activations (128-bit), and splits results back into bytes |
| WPU | `WPU.sv` | Converts each 8-bit weight to a 5-bit code |
| Weight Memory | `WMEM_Wrapper.sv` | 8192 × 160 bits, holds 256 weight tiles |
| Unified Buffer | `UB_Wrapper.sv` | 16384 × 128 bits, holds 512 activation or result tiles |
| Data Setup | `Data_Setup.sv` | Skews activation rows before they enter the array |
| Systolic Array | `RSA.sv`, `RPE.sv` | 32 × 32 reduced-precision processing elements |
| Accumulator | `ACC.sv` | 32 × 32 entries of 29 bits, accumulates over K tiles and adds bias |
| ReLU / Requantization | `OP.sv` | Optional ReLU, multiply and shift, saturation to signed 4 bits |
| System Controller | `TSC.sv` | Runs one command at a time |

</div>

`TOP.sv` connects the bridge and the TPU. `CHIP.v` adds the I/O registers (`IO_REG.sv`) and the I/O pads.

## Reduced-Precision Arithmetic

### Most Significant Run (MSR)

Trained weights are mostly close to zero. After conversion to 8-bit fixed point, their upper bits only repeat the sign bit. This repeated part is called a *most significant run* (MSR) [6], underlined in the figure below.

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figure/msr_dark.svg">
  <img src="figure/msr.svg" alt="Twenty weights and their 8-bit fixed-point codes, with the most significant run of each code underlined" width="760">
</picture>
</div>

If the top four bits are all equal, the weight is called MSR-4, and three of those bits carry no information. The table shows how common this is in four networks trained on MNIST.

<div align="center">

| Model | Weights | MSR-4 ratio | FP32 accuracy | INT8 accuracy |
|:---:|:---:|:---:|:---:|:---:|
| MLP | 535,040 | 99.97% | 97.98% | 98.03% |
| LeNet | 61,470 | 98.91% | 97.97% | 97.90% |
| ResNet-18 | 11,163,200 | 99.99% | 99.65% | 99.64% |
| AlexNet | 28,504,640 | 99.98% | 99.64% | 99.63% |

</div>

These numbers use Q1.7 fixed point for the weights (`round(w × 128)`) and floating-point activations. Per-layer records, including MSR-3 to MSR-7, are in [experiment.md](model/experiment.md).

### 5-Bit Weight Format

Following the reduced-precision architecture in [4], the WPU uses this to store every weight in 5 bits: one shift flag and four payload bits.

```text
MSR-4     : {1'b0, weight[4:1]}
Non-MSR-4 : {1'b1, weight[7:4]}
```

The RPE appends a fixed 1 below each payload. This sits near the middle of the dropped range, which keeps the average error small without storing the bit.

```text
weight_5b     = {weight_payload, 1'b1}
activation_5b = {activation_payload, 1'b1}
contribution  = shift_flag ? (product << 6) : (product << 3)
```

<div align="center">

| Weight | Binary | MSR-4 | Stored code | Value used |
|:---:|:---:|:---:|:---:|:---:|
| 13 | `0000_1101` | Yes | `0_0110` | 13 |
| −14 | `1111_0010` | Yes | `0_1001` | −13 |
| −87 | `1010_1001` | No | `1_1010` | −88 |
| 98 | `0110_0010` | No | `1_0110` | 104 |

</div>

## Programming Model

A matrix multiplication is split into 32 × 32 × 32 tiles. The host sends one 512-bit command, waits for `done`, and then sends the next one. Scheduling and memory allocation are handled by software.

<div align="center">

| Opcode | Command | Function |
|:---:|:---:|---|
| 0 | `NOP` | No operation |
| 1 | `LOAD_W` | Load a weight tile into weight memory |
| 2 | `PRELOAD_W` | Move a weight tile from weight memory into the array |
| 3 | `LOAD_A` | Load an activation tile into the unified buffer |
| 4 | `GEMM` | Multiply one tile and accumulate the result |
| 5 | `STORE_C` | Requantize the result, write it to the unified buffer, and send it to the host |
| 6 | `READ_UB` | Read a tile from the unified buffer |
| 7 | `LOAD_BIAS` | Load a 32-lane bias vector |

</div>

One operation supports up to M = 1024, N = 4096, and K = 8192. See [COMMAND_PROTOCOL.md](docs/COMMAND_PROTOCOL.md) for the descriptor fields and data formats.

The Python compiler takes a trained model, quantizes it, splits it into tiles, and generates the command stream, input data, and expected output. It supports linear and Conv2D layers. See [MODEL_COMPILER.md](docs/MODEL_COMPILER.md).

## Results

### Accuracy

The table compares FP32 with the 5-bit weights that the hardware uses, on all 10,000 MNIST test images. Weights are quantized by the project compiler, which scales each layer to the full 8-bit range instead of using Q1.7. This gives smaller rounding errors but fewer MSR-4 weights: 52.0% for the MLP, 35.2% for LeNet, 97.3% for ResNet-18, and 99.2% for AlexNet. Activations stay in floating point.

<div align="center">

| Model | FP32 | 5-bit weights | Weights quantized to 0 |
|:---:|:---:|:---:|:---:|
| MLP | 97.98% | 98.08% | 1.7% |
| LeNet | 97.97% | 97.70% | 1.2% |
| ResNet-18 | 99.65% | 66.69% | 75.9% |
| AlexNet | 99.64% | 31.31% | 91.7% |

</div>

MLP and LeNet keep their accuracy. ResNet-18 and AlexNet do not, because most of their weights quantize to 0 and the fixed 1 in the RPE turns each 0 into a small positive value. In the same test with zero weights kept at 0, they reach 99.62% and 99.66%. The current RTL has no path for zero weights.

The MLP was also evaluated with the full bit-true hardware model, which adds 4-bit activations, integer requantization, and accumulator widths. It reaches **97.46%**, 0.52 points below FP32.

### Verification

<div align="center">

| Stage | Result | Notes |
|:---:|:---:|---|
| RTL simulation | 28 / 28 passed | Directed regression against the Python model |
| Gate-level simulation | 28 / 28 passed | Post-synthesis netlist with SDF, 100 MHz simulation clock |
| Post-layout simulation | 28 / 28 passed | Maximum-delay SDF, 1 GHz clock, timing-check messages disabled |

</div>

Setup and hold at 1 GHz are covered by static timing analysis, not by simulation. The test cases are listed in [VERIFICATION.md](docs/VERIFICATION.md).

### Physical Implementation

The final layout in IC Compiler II, with routing and metal fill hidden:

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figure/layout_dark.png">
  <img src="figure/layout.png" alt="Final chip layout with the unified buffer, weight memory, standard cells, I/O pads, and bumps marked" width="800">
</picture>
</div>

Timing is measured in IC Compiler II with dummy metal fill included. DRC and LVS are run in IC Validator.

<div align="center">

| Item | Result |
|:---:|---|
| Die / core | 1819.3 × 1819.0 µm / 1351.5 × 1351.3 µm |
| SRAM macros | 160 (64 weight memory, 96 unified buffer) |
| I/O | 26 signal pads, 121 bumps at 150 µm pitch |
| Synthesized cell area | 995,883 µm², including SRAM |
| Setup, 0.72 V, 125 °C | +2.8 ps worst slack, no violations |
| Hold, 0.88 V, 125 °C | +0.6 ps worst slack, no violations |
| DRC / antenna | Clean, no waivers |
| LVS | All devices, nets, and ports match, with the pin exceptions below |
| Power | 303 mW, estimated without simulated switching activity |
| IR drop | VDD 5.5 mV, VSS 7.4 mV |

</div>

LVS treats standard cells, SRAMs, and pads as black boxes. The direct run reports `FAIL` because the well pins `VPP` / `VBB` and one unused pad pin (`PUDELAY`) are not recognized in the layout. With these pins excluded, it passes, so well connections are not verified by LVS.

## Getting Started

### Requirements

<div align="center">

| Task | Tools |
|:---:|:---:|
| Compiler and bit-true model | Python 3, NumPy |
| Training and model export | PyTorch, torchvision |
| Simulation | Synopsys VCS |
| Synthesis | Synopsys Design Compiler |
| Place and route | Synopsys IC Compiler II, IC Validator |

</div>

Simulation of the full design, synthesis, and layout also need the TSMC ADFP 16 nm libraries, which are not included in this repository.

### Python Checks

These commands need no EDA tools.

```sh
git clone -c core.autocrlf=false https://github.com/akira2963753/tpu-accelerator-lite.git
cd tpu-accelerator-lite/src/00_TESTBED

python3 compiler/check_compiler.py               # compiler self-check
python3 compiler/tpu_compiler.py replay pattern  # check the committed MNIST MLP test
```

`core.autocrlf=false` keeps the original line endings on Windows. Without it, the checksums of the pattern files do not match.

### Simulation and Synthesis

Each script must run from its own directory. Every line below starts from the repository root.

```sh
cd src/01_RTL  && ./01_run                             # RTL simulation
cd src/02_SYN  && make -f ../00_TESTBED/makefile syn   # synthesis
cd src/03_GATE && ./03_run                             # gate-level simulation
cd src/05_POST && ./05_run                             # post-layout simulation
```

The committed test pattern is the MNIST MLP with a batch of 32 images. To generate and run the 28-case regression instead, use the command below. It replaces the files in `src/00_TESTBED/pattern`.

```sh
cd src/01_RTL && make -f ../00_TESTBED/makefile rtl_regress
```

Library paths in `src/02_SYN/syn16.tcl`, the `file.f` lists, and `src/04_APR` must be changed to match your environment.

### Place and Route

The ICC2 and IC Validator scripts are in `src/04_APR/script`. Timing and DRC fixes after routing are specific to each run, so this part is not fully automatic. The notes in [`apr/`](apr/00_prepare.md) explain every step.

## Repository Structure

```text
tpu-accelerator-lite/
├── src/
│   ├── 00_TESTBED/   # Testbench, compiler, bit-true model, test patterns
│   ├── 01_RTL/       # RTL
│   ├── 02_SYN/       # Synthesis script
│   ├── 03_GATE/      # Gate-level simulation
│   ├── 04_APR/       # Place and route scripts, constraints, progress log
│   └── 05_POST/      # Post-layout simulation
├── model/            # PyTorch training and INT8 evaluation
├── docs/             # Command protocol, compiler, and verification documents
├── apr/              # Place and route tutorial notes
└── figure/           # Figures and draw.io sources
```

## Documentation

<div align="center">

| Document | Content |
|:---:|---|
| [COMMAND_PROTOCOL.md](docs/COMMAND_PROTOCOL.md) | Command descriptor, memory organization, data formats |
| [MODEL_COMPILER.md](docs/MODEL_COMPILER.md) | Model export, compilation, accuracy evaluation |
| [MODEL_COMPILER_SPEC.md](docs/MODEL_COMPILER_SPEC.md) | Compiler specification |
| [VERIFICATION.md](docs/VERIFICATION.md) | Test cases and simulation flow |
| [Place and route notes](apr/00_prepare.md) | Nine-part ICC2 tutorial from data preparation to sign-off, in Traditional Chinese |

</div>

## Limitations

- A weight of 0 cannot be represented, so networks with many zero weights lose accuracy. See [Accuracy](#accuracy).
- The design is an academic project and has not been fabricated.
- One 32 × 32 × 32 `GEMM` tile takes 105 cycles, so the array reaches about 30% of its peak throughput during `GEMM`.
- The 8-bit host bus needs 1,024 beats to load one weight tile, about ten times the length of a `GEMM` tile, so performance depends on how often loaded tiles are reused.
- Commands run one at a time. There is no command queue or overlap between loading and computing.
- Timing sign-off uses IC Compiler II only, and post-layout simulation with minimum delays has not been run.
- Setup and hold are clean, but 21 tie-cell nets still exceed the maximum capacitance limit, and one SRAM clock pin exceeds the maximum transition limit by less than 5 ps.

## References

[1] N. P. Jouppi, C. Young, N. Patil, D. Patterson, G. Agrawal, R. Bajwa, S. Bates, N. Boden, A. Borchers, and R. Boyle, "In-Datacenter Performance Analysis of a Tensor Processing Unit," in *Proc. 44th Annu. Int. Symp. Comput. Archit.*, pp. 3–4, June 2017.

[2] S. Hashemi, R. I. Bahar, and S. Reda, "DRUM: A Dynamic Range Unbiased Multiplier for Approximate Applications," in *Proc. IEEE/ACM Int. Conf. Computer-Aided Design*, pp. 419–420, Nov. 2015.

[3] M. E. Elbtity, P. S. Chandarana, B. Reidy, J. K. Eshraghian, and R. Zand, "APTPU: Approximate Computing Based Tensor Processing Unit," *IEEE Trans. Circuits Syst. I*, vol. 69, no. 12, pp. 5135–5144, Dec. 2022.

[4] S.-K. Lu and Y.-X. Huang, "[Weight-Aware and Reduced-Precision Architecture Designs for Low-Cost AI Accelerators](https://hdl.handle.net/11296/zs6qk8)," Master's thesis, National Taiwan University of Science and Technology, pp. 42–45, 2024.

[5] A. Samajdar, Y. Zhu, P. Whatmough, M. Mattina, and T. Krishna, "SCALE-Sim: Systolic CNN Accelerator Simulator," arXiv preprint arXiv:1811.02883, 2018.

[6] T. F. Hsieh, J. F. Li, J. S. Lai, C. Y. Lo, D. M. Kwai, and Y. F. Chou, "Refresh Power Reduction of DRAMs in DNN Systems Using Hybrid Voting and ECC Method," in *Proc. IEEE International Test Conference in Asia*, pp. 41–46, Sep. 2020.

## License

Released under the [MIT License](LICENSE).

# Mamba-3 CPU decode-step bonus

This directory contains a small CPU implementation and validation harness for the optional Mamba-3 bonus
from Project 1. It is a **single-head recurrent-core decode microbenchmark**, not a full Mamba-3 model or
projection stack.

## Project-spec checklist

- CPU PyTorch reference for a one-layer decode recurrence, based on the official upstream CPU-reference
  equations and rotary-reference equations.
- SISO reference and plain C++ implementation; AVX2 implementation also compiled and measured.
- Rank-4 MIMO reference and C++ scalar/AVX2 implementations.
- SISO and MIMO output/state trajectories checked at each of 1,000 consecutive steps.
- Mamba-2 exponential-Euler SISO baseline with the same `P=16`, `N=32` recurrent state shape.
- Per-step latency and estimated arithmetic intensity recorded in CSV.
- Peak RSS of the C++ kernel and sampled RSS of the Python/PyTorch harness are recorded.
- No checkpoint/model weights required; random, deterministic synthetic step inputs are used for kernel
  correctness and timing.
- ggml wrapper: implemented in `mamba3_ggml_bench.cpp` (see below). Benchmarked at 2.00 us/step (1 thread).

The ggml wrapper is implemented in `mamba3_ggml_bench.cpp`. It builds a ggml graph with a custom
Mamba-3 operator (using `ggml_custom_4d`) and benchmarks it like the main project's GDN driver.
Build it against the llama.cpp CPU build in WSL2:
```bash
g++ -O3 -march=native -std=c++17 \
  -I"$HOME/llama.cpp/ggml/include" \
  bonus/mamba3_cpu/mamba3_ggml_bench.cpp -o "$HOME/m3_ggml_bench" \
  -L"$HOME/llama.cpp/build/bin" -lggml -lggml-cpu -lggml-base \
  -Wl,-rpath,"$HOME/llama.cpp/build/bin" -fopenmp -lpthread -ldl
"$HOME/m3_ggml_bench" --threads 1
```

## Provenance and recurrence

Paper: [Mamba-3: Improved Sequence Modeling using State Space Principles, arXiv:2603.15569](https://arxiv.org/abs/2603.15569).
Official reference repository: [state-spaces/mamba](https://github.com/state-spaces/mamba), inspected at commit
`e9594ce1c732d97440f0332fdc43170a2294dbfa`.

The Mamba-3 exponential-trapezoidal recurrence is

`h_t = alpha_t h_(t-1) + beta_t B_(t-1) x_(t-1) + gamma_t B_t x_t`,

where `alpha=exp(A*dt)`, `beta=(1-trap)*dt*alpha`, and `gamma=trap*dt`. The CPU reference also applies the
official data-dependent angle accumulation and rotary transform to B/C before the state update. For MIMO,
rank R input contributions are summed into the same state; the readout has R outputs and an output projection.
This is the key test: increased recurrence work, fixed recurrent-state dimensions.

The upstream module's fused `mamba3_step_fn` is a CUTLASS/CuTe CUDA kernel and asserts that tensors are CUDA
tensors. The project therefore runs its pure-PyTorch reference-equation port on CPU. The equations and tensor
contract follow upstream `selective_state_update_fused_ref_v2` in
`mamba_ssm/ops/cute/mamba3/mamba3_step_fn.py`; rotary preprocessing follows
`apply_rotary_qk_inference_reference` in
`mamba_ssm/ops/triton/mamba3/mamba3_mimo_rotary_step.py`. The CPU reference is independently implemented in
`reference_cpu.py` (not a direct import of the CUDA-dependent module).

Pretrained checkpoints are public: [Mamba-3 SISO 893M](https://huggingface.co/state-spaces/mamba3-siso-893m)
and [Mamba-3 MIMO 1.5B](https://huggingface.co/state-spaces/mamba3-mimo-1.5b) were available when checked.
They were not loaded for this recurrent-core test; synthetic deterministic step tensors isolate recurrence
correctness and CPU cost without requiring model projections or multi-gigabyte weights.

## Tested shape and method

- One head, value dimension `P=16`, state dimension `N=32`; recurrent SSM state is `P*N=512` float64
  elements (4 KiB). MIMO rank is 4; the SSM state shape remains unchanged.
- 1,000 deterministic consecutive steps for each correctness case; `torch.float64` CPU reference.
- Maximum absolute error is recorded separately for SSM state, output, angle state, previous-B cache, and
  previous-X cache. Tolerance: `atol=2e-10`, `rtol=2e-9`.
- Timings: seven trials, each replaying the 1,000-step sequence from a reset state. Reported latency is mean
  elapsed time divided by steps. `scalar` disables GCC loop and SLP auto-vectorization; `avx2` explicitly uses
  AVX2 vector operations.
- Arithmetic intensity is an **estimate** from counted recurrence arithmetic and modeled tensor traffic.
  The traffic model counts logical tensor reads/writes and excludes reused RMSNorm/rotary scratch buffers;
  FLOP estimates omit transcendental costs (exp/tanh/sigmoid/rsqrt/sin/cos) and full model projection layers.
  The formulas and limitations are encoded in `run_bonus.py`.

## Measured results (this machine, AMD Ryzen 5 5625U)

| Step | Backend | Mean us/step | Std us | Estimated FLOP/byte | Max abs reference error |
|---|---:|---:|---:|---:|---:|
| Mamba-2 SISO | AVX2 | 0.8792 | 0.0630 | 0.2885 | 1.39e-16 |
| Mamba-3 SISO | scalar | 5.5145 | 0.6694 | 0.3724 | 1.33e-15 |
| Mamba-3 SISO | AVX2 | 3.7505 | 0.5111 | 0.3724 | 1.33e-15 |
| Mamba-3 MIMO rank 4 | scalar | 17.6697 | 0.3875 | 0.8810 | 1.33e-15 |
| Mamba-3 MIMO rank 4 | AVX2 | 12.0736 | 0.5774 | 0.8810 | 1.33e-15 |

For the tested CPU kernel, MIMO rank 4 took about **3.22x** the AVX2 SISO time (12.07 vs 3.75 us/step),
so the extra work did **not** come at little cost here. Its estimated arithmetic intensity is about 2.37x
SISO (0.881 vs 0.372 FLOP/byte), while latency rises 3.22x. The extra rank work therefore remains visible on
this CPU; unlike the GPU target described in the paper, this kernel does not hide it behind memory reads.
The Mamba-2 comparator is the SISO exponential-Euler recurrent core with direct B/C vectors at the same
state shape; none of these timings are full-block/model comparisons.

The largest sampled C++ kernel peak RSS was **16.9 MiB** (rank-4 MIMO), and the sampled Python/PyTorch
harness peak was **212.79 MiB**. Their conservative sum is under **230 MiB**, comfortably below the 0.5 GB
bonus budget; both measurements are listed in `results/mamba3_cpu_validation.txt`.

Raw numbers and validation summary:

- `results/mamba3_cpu_results.csv`
- `results/mamba3_cpu_validation.txt`
- `results/mamba3_cpu_comparison.png`
- `plots/fig1_latency.png`, `plots/fig2_intensity.png`, `plots/fig3_backend.png`
- `report.docx` — bonus report (same format as main project report)

## Reproduce on Windows x64 with AVX2-capable GCC

This directory is self-contained. The tested environment used Python 3.10, PyTorch 2.7.1 CPU, NumPy 2.2.6,
psutil 7.2.2, matplotlib, and MSYS2 UCRT64 GCC 13.1. From this directory, install dependencies in a
disposable virtual environment:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==2.2.6 psutil==7.2.2 matplotlib
```

Ensure `g++` from an AVX2-capable GCC toolchain is on `PATH`, then run:

```powershell
.\.venv\Scripts\python.exe run_bonus.py
.\.venv\Scripts\python.exe plot_bonus.py
```

`run_bonus.py` builds separate scalar and AVX2 binaries, generates fixed test tensors, validates SISO/MIMO and
Mamba-2 output traces, samples memory, and writes results. The AVX2 build requires an AVX2-capable x86 CPU.

To also build and benchmark the optional ggml wrapper (requires llama.cpp CPU build in WSL2):

```bash
g++ -O3 -march=native -std=c++17 \
  -I"$HOME/llama.cpp/ggml/include" \
  mamba3_ggml_bench.cpp -o "$HOME/m3_ggml_bench" \
  -L"$HOME/llama.cpp/build/bin" -lggml -lggml-cpu -lggml-base \
  -Wl,-rpath,"$HOME/llama.cpp/build/bin" -fopenmp -lpthread -ldl
"$HOME/m3_ggml_bench" --threads 1
```

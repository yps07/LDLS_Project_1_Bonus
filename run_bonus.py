#!/usr/bin/env python3
"""Generate CPU reference traces, compile SISO/MIMO kernels, validate, and benchmark."""
from __future__ import annotations

import csv
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from reference_cpu import (
    STEPS,
    make_case,
    mamba2_reference,
    mamba3_reference,
    read_output,
    write_case,
    write_expected,
)

ROOT = Path(__file__).resolve().parent
GENERATED = ROOT / "generated"
RESULTS = ROOT / "results"
SOURCE = ROOT / "mamba3_cpu.cpp"
ATOL = 2.0e-10
RTOL = 2.0e-9


def compiler_path() -> str:
    found = shutil.which("g++")
    if found:
        return found
    fallback = Path(r"C:\msys64\ucrt64\bin\g++.exe")
    if fallback.exists():
        return str(fallback)
    raise RuntimeError("g++ not found; install/use an x64 GCC toolchain with AVX2 support.")


def compile_kernels() -> tuple[Path, Path, str]:
    GENERATED.mkdir(parents=True, exist_ok=True)
    compiler = compiler_path()
    scalar = GENERATED / "mamba3_cpu_scalar.exe"
    avx2 = GENERATED / "mamba3_cpu_avx2.exe"
    common = [compiler, "-O3", "-std=c++17", "-DNDEBUG", str(SOURCE)]
    subprocess.run(
        common + ["-fno-tree-vectorize", "-fno-tree-slp-vectorize", "-o", str(scalar)],
        check=True,
    )
    subprocess.run(common + ["-mavx2", "-mfma", "-DUSE_AVX2=1", "-o", str(avx2)], check=True)
    return scalar, avx2, compiler


def compare_trace(expected_torch, actual: np.ndarray, rank: int, mode: str) -> dict:
    expected = expected_torch.detach().cpu().contiguous().numpy().astype("<f8", copy=False)
    if expected.shape != actual.shape:
        raise AssertionError(f"trace shape mismatch: reference={expected.shape}, kernel={actual.shape}")
    diff = np.abs(expected - actual)
    if not np.isfinite(actual).all():
        raise AssertionError(f"{mode}: kernel trace contains NaN/Inf")
    if not np.allclose(expected, actual, atol=ATOL, rtol=RTOL):
        flat = int(np.argmax(diff))
        raise AssertionError(
            f"{mode}: failed allclose atol={ATOL} rtol={RTOL}; "
            f"max_abs={diff.flat[flat]:.4e} at flat index {flat}"
        )
    n, p, a = 32, 16, 8
    state_elems = n * p
    out_elems = p
    if mode == "m3":
        cuts = {
            "state": slice(0, state_elems),
            "output": slice(state_elems, state_elems + out_elems),
            "angle": slice(state_elems + out_elems, state_elems + out_elems + a),
            "B_cache": slice(state_elems + out_elems + a,
                             state_elems + out_elems + a + rank * n),
            "x_cache": slice(state_elems + out_elems + a + rank * n, None),
        }
    else:
        cuts = {
            "state": slice(0, state_elems),
            "output": slice(state_elems, None),
        }
    return {
        "max_abs": float(diff.max()),
        "component_max_abs": {
            name: float(np.abs(expected[:, sl] - actual[:, sl]).max())
            for name, sl in cuts.items()
        },
        "steps": actual.shape[0],
        "atol": ATOL,
        "rtol": RTOL,
    }


def estimated_traffic_and_flops(mode: str, rank: int) -> tuple[int, int, float]:
    # Float64 traffic estimate for the timed recurrence, state reads+writes included.
    n, p, a = 32, 16, 8
    if mode == "m2":
        # Exponential-Euler SISO: h <- exp(A*dt)h + dt*B*x; y <- C·h + D*x.
        # Count 3 operations per state element, one x*dt coefficient per value,
        # the C reduction, and the skip path. Transcendentals are excluded.
        bytes_step = 8 * (2 * p * n + 2 * n + 2 * p + 3)
        flops_step = 3 * p * n + p + p * (2 * n - 1) + 2 * p
    else:
        # Logical tensor traffic: state R/W; raw B/C plus biases; cached previous
        # B R/W; current/previous X, Z and output; x/z/out projections; angle state
        # and input; scalar controls. Intermediate RMSNorm/rotary scratch is reused
        # and is excluded. All byte counts assume float64.
        doubles = (2 * p * n + 6 * rank * n + 5 * p + 3 * rank * p
                   + 3 * a + 4)
        bytes_step = 8 * doubles
        # Approximate arithmetic: state update and rank coefficients, C reductions,
        # skip/gate/output projection, RMSNorm, and rotary arithmetic. Exp/tanh/
        # sigmoid/rsqrt/sin/cos/division costs are omitted; reductions are estimates.
        flops_step = (
            p * n * (1 + 4 * rank)
            + rank * p * (4 + 2 * n - 1 + 8)
            + p * rank
            + 6 * rank * n
            + a * (3 + 12 * rank)
        )
    return bytes_step, flops_step, flops_step / bytes_step


def parse_bench(stdout: str) -> tuple[float, float, float]:
    for line in stdout.splitlines():
        if line.startswith("BENCH,"):
            parts = line.strip().split(",")
            return tuple(float(x) for x in parts[-3:])
    raise RuntimeError("C++ benchmark output did not contain a BENCH record:\n" + stdout)


def run_one(exe: Path, inp: Path, out: Path, mode: str, backend: str):
    proc = subprocess.Popen(
        [str(exe), str(inp), str(out), mode, backend],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    peak_rss_bytes = 0
    try:
        child = psutil.Process(proc.pid)
    except psutil.Error:
        child = None
    while proc.poll() is None:
        if child is not None:
            try:
                peak_rss_bytes = max(peak_rss_bytes, child.memory_info().rss)
            except psutil.Error:
                pass
        time.sleep(0.005)
    stdout, stderr = proc.communicate()
    if proc.returncode != 0:
        raise RuntimeError(f"kernel failed ({mode}/{backend}):\n{stderr}\n{stdout}")
    if child is not None:
        try:
            peak_rss_bytes = max(peak_rss_bytes, child.memory_info().rss)
        except psutil.Error:
            pass
    mean_us, std_us, min_us = parse_bench(stdout)
    return mean_us, std_us, min_us, peak_rss_bytes


def main():
    GENERATED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    scalar_exe, avx2_exe, compiler = compile_kernels()
    harness_process = psutil.Process(os.getpid())
    harness_peak_rss_bytes = harness_process.memory_info().rss

    records = []
    validation_lines = [
        "Mamba-3 CPU decode validation",
        f"Reference: CPU PyTorch port of upstream selective_state_update_fused_ref_v2",
        "Rotary reference: upstream apply_rotary_qk_inference_reference equations",
        "Upstream: https://github.com/state-spaces/mamba (commit e9594ce1c732d97440f0332fdc43170a2294dbfa)",
        "Paper: https://arxiv.org/abs/2603.15569",
        f"Host: {platform.processor()}",
        f"PyTorch: {torch.__version__} (CPU)",
        f"Compiler: {compiler}",
        f"Steps per correctness case: {STEPS}; tolerance: atol={ATOL}, rtol={RTOL}",
        "State shape: [value_head_dim=16, state_size=32] (512 float64 state elements)",
        "",
    ]

    fixtures = [
        ("m3_siso", 1, "m3"),
        ("m3_mimo_r4", 4, "m3"),
        ("m2_siso_baseline", 1, "m2"),
    ]
    for name, rank, mode in fixtures:
        case = make_case(rank, seed=20260316 + rank)
        harness_peak_rss_bytes = max(
            harness_peak_rss_bytes, harness_process.memory_info().rss
        )
        in_path = GENERATED / f"{name}.in.bin"
        expected_path = GENERATED / f"{name}.expected.bin"
        write_case(str(in_path), case)
        reference = mamba3_reference(case) if mode == "m3" else mamba2_reference(case)
        harness_peak_rss_bytes = max(
            harness_peak_rss_bytes, harness_process.memory_info().rss
        )
        write_expected(str(expected_path), reference, case, mode=1 if mode == "m3" else 2)

        variants = [("scalar", scalar_exe), ("avx2", avx2_exe)]
        for backend, exe in variants:
            out_path = GENERATED / f"{name}.{backend}.out.bin"
            mean_us, std_us, min_us, peak_rss_bytes = run_one(
                exe, in_path, out_path, mode, backend
            )
            rank_out = rank
            actual = read_output(str(out_path), mode=1 if mode == "m3" else 2)
            validation = compare_trace(reference, actual, rank_out, mode)
            harness_peak_rss_bytes = max(
                harness_peak_rss_bytes, harness_process.memory_info().rss
            )
            bytes_step, flops_step, intensity = estimated_traffic_and_flops(mode, rank)
            records.append({
                "case": name,
                "mode": "Mamba-3 SISO" if name == "m3_siso" else
                        "Mamba-3 MIMO rank-4" if name == "m3_mimo_r4" else "Mamba-2 SISO",
                "backend": backend,
                "state_elements": 16 * 32,
                "rank": rank,
                "steps_per_sequence": STEPS,
                "repetitions": 7,
                "mean_us_per_step": mean_us,
                "std_us_per_step": std_us,
                "min_us_per_step": min_us,
                "kernel_peak_rss_kb": round(peak_rss_bytes / 1024.0, 1),
                "estimated_bytes_per_step": bytes_step,
                "estimated_flops_per_step": flops_step,
                "estimated_arithmetic_intensity_flop_per_byte": f"{intensity:.6f}",
                "max_abs_error_vs_torch": f"{validation['max_abs']:.6e}",
                "validation_atol": ATOL,
                "validation_rtol": RTOL,
            })
            validation_lines.append(
                f"{name} / {backend}: PASS; max_abs={validation['max_abs']:.6e}; "
                f"kernel_peak_rss={peak_rss_bytes / (1024*1024):.2f} MiB; "
                f"components={validation['component_max_abs']}"
            )
            print(
                f"PASS {name:18s} {backend:6s}: {mean_us:.4f} us/step "
                f"(std {std_us:.4f}), max abs error {validation['max_abs']:.3e}"
            )

    csv_path = RESULTS / "mamba3_cpu_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fields = list(records[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    validation_path = RESULTS / "mamba3_cpu_validation.txt"
    validation_lines.append(
        f"Python/PyTorch harness sampled peak RSS: "
        f"{harness_peak_rss_bytes / (1024*1024):.2f} MiB"
    )
    validation_path.write_text("\n".join(validation_lines) + "\n", encoding="utf-8")

    print(f"Wrote benchmark CSV: {csv_path}")
    print(f"Wrote validation log: {validation_path}")


if __name__ == "__main__":
    main()

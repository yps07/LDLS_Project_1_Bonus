"""CPU PyTorch reference/test vectors for the Mamba-3 decode-step bonus.

The state update follows the upstream pure-PyTorch
`selective_state_update_fused_ref_v2` equations from
state-spaces/mamba/mamba_ssm/ops/cute/mamba3/mamba3_step_fn.py. The upstream
module's fused entry point asserts CUDA tensors, so this file isolates the
reference math for CPU execution. The rotary preprocessing follows
`apply_rotary_qk_inference_reference` in
state-spaces/mamba/mamba_ssm/ops/triton/mamba3/mamba3_mimo_rotary_step.py.

This is a one-head recurrent-core test fixture, not a full model/projection.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import List

import numpy as np
import torch

torch.set_num_threads(1)
DTYPE = torch.float64
STEPS = 1000
STATE_N = 32
HEAD_P = 16
ANGLE_N = STATE_N // 4
EPS = 1.0e-5
INPUT_MAGIC = b"M3CPU001"
OUTPUT_MAGIC = b"M3OUT001"


@dataclass
class Step:
    a: float
    dt: float
    trap: float
    skip: float
    x: torch.Tensor
    b_raw: torch.Tensor
    c_raw: torch.Tensor
    b_bias: torch.Tensor
    c_bias: torch.Tensor
    angle_proj: torch.Tensor
    x_proj: torch.Tensor
    out_proj: torch.Tensor
    z: torch.Tensor
    z_proj: torch.Tensor


@dataclass
class Case:
    rank: int
    state0: torch.Tensor
    b_state0: torch.Tensor
    x_state0: torch.Tensor
    angle_state0: torch.Tensor
    steps: List[Step]


def _randn(g, shape, scale=1.0):
    return torch.randn(shape, generator=g, dtype=DTYPE) * scale


def make_case(rank: int, seed: int) -> Case:
    if rank not in (1, 4):
        raise ValueError("Expected SISO rank 1 or MIMO rank 4.")
    g = torch.Generator(device="cpu").manual_seed(seed)
    steps = []
    for _ in range(STEPS):
        a = -0.12 - 0.25 * torch.rand((), generator=g, dtype=DTYPE).item()
        dt = 0.01 + 0.04 * torch.rand((), generator=g, dtype=DTYPE).item()
        trap = 0.15 + 0.70 * torch.rand((), generator=g, dtype=DTYPE).item()
        skip = 0.05 + 0.10 * torch.rand((), generator=g, dtype=DTYPE).item()
        x = _randn(g, (HEAD_P,), 0.12)
        b_raw = _randn(g, (rank, STATE_N), 0.6)
        c_raw = _randn(g, (rank, STATE_N), 0.6)
        b_bias = _randn(g, (rank, STATE_N), 0.015)
        c_bias = _randn(g, (rank, STATE_N), 0.015)
        angle_proj = _randn(g, (ANGLE_N,), 0.06)
        if rank == 1:
            x_proj = torch.ones((rank, HEAD_P), dtype=DTYPE)
            out_proj = torch.ones((rank, HEAD_P), dtype=DTYPE)
            z_proj = torch.ones((rank, HEAD_P), dtype=DTYPE)
        else:
            # Start from the official MIMO module's rank-normalized projection initialization.
            x_proj = torch.full((rank, HEAD_P), 1.0 / rank, dtype=DTYPE)
            out_proj = torch.full((rank, HEAD_P), 1.0 / rank, dtype=DTYPE)
            z_proj = torch.ones((rank, HEAD_P), dtype=DTYPE)
        z = _randn(g, (HEAD_P,), 0.1)
        steps.append(Step(a, dt, trap, skip, x, b_raw, c_raw, b_bias, c_bias,
                          angle_proj, x_proj, out_proj, z, z_proj))
    return Case(
        rank=rank,
        state0=torch.zeros((HEAD_P, STATE_N), dtype=DTYPE),
        b_state0=torch.zeros((rank, STATE_N), dtype=DTYPE),
        x_state0=torch.zeros((HEAD_P,), dtype=DTYPE),
        angle_state0=torch.zeros((ANGLE_N,), dtype=DTYPE),
        steps=steps,
    )


def _rmsnorm_with_bias(v: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    # The official layer uses learned RMSNorm weights; this synthetic fixture sets them to one.
    return v * torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + EPS) + bias


def _rotate_qk(v: torch.Tensor, theta: torch.Tensor, rank: int) -> torch.Tensor:
    """Official reference rotary layouts: interleaved pairs for SISO, split-half for MIMO."""
    out = v.clone()
    c, s = torch.cos(theta), torch.sin(theta)
    half = STATE_N // 2
    for i in range(theta.numel()):
        j0, j1 = (2 * i, 2 * i + 1) if rank == 1 else (i, i + half)
        u, w = v[:, j0].clone(), v[:, j1].clone()
        out[:, j0] = u * c[i] - w * s[i]
        out[:, j1] = u * s[i] + w * c[i]
    return out


def _reference_recurrence(state, b_prev, x_prev, b_cur, c_cur, x, x_proj,
                          out_proj, z, z_proj, a, dt, trap, skip):
    """CPU adaptation of official selective_state_update_fused_ref_v2 math."""
    alpha = torch.exp(torch.tensor(a * dt, dtype=DTYPE))
    beta = (1.0 - trap) * dt * alpha
    gamma = trap * dt
    x_rank = x_proj * x.unsqueeze(0)
    x_prev_rank = x_proj * x_prev.unsqueeze(0)
    current_term = torch.einsum("rp,rn->pn", gamma * x_rank, b_cur)
    previous_term = torch.einsum("rp,rn->pn", beta * x_prev_rank, b_prev)
    state_new = alpha * state + current_term + previous_term
    y_rank = torch.einsum("pn,rn->rp", state_new, c_cur)
    y_rank = y_rank + skip * x_rank
    gate = z_proj * z.unsqueeze(0)
    y_rank = y_rank * gate * torch.sigmoid(gate)
    y = (y_rank * out_proj).sum(dim=0)
    return state_new, y


def mamba3_reference(case: Case) -> torch.Tensor:
    rank = case.rank
    state = case.state0.clone()
    b_prev = case.b_state0.clone()
    x_prev = case.x_state0.clone()
    angle_state = case.angle_state0.clone()
    frame_trace = []
    for step in case.steps:
        theta = angle_state + torch.tanh(step.angle_proj) * step.dt * math.pi
        b_cur = _rotate_qk(_rmsnorm_with_bias(step.b_raw, step.b_bias), theta, rank)
        c_cur = _rotate_qk(_rmsnorm_with_bias(step.c_raw, step.c_bias), theta, rank)
        state, y = _reference_recurrence(
            state, b_prev, x_prev, b_cur, c_cur, step.x, step.x_proj,
            step.out_proj, step.z, step.z_proj, step.a, step.dt,
            step.trap, step.skip,
        )
        angle_state = theta
        b_prev, x_prev = b_cur.clone(), step.x.clone()
        frame_trace.append(torch.cat((state.flatten(), y, angle_state, b_prev.flatten(), x_prev)))
    return torch.stack(frame_trace)


def mamba2_reference(case: Case) -> torch.Tensor:
    """Mamba-2 exponential-Euler SISO comparison at the same P x N state size."""
    if case.rank != 1:
        raise ValueError("Mamba-2 comparison uses rank 1.")
    state = case.state0.clone()
    frames = []
    for step in case.steps:
        # Mamba-2 SISO exponential-Euler recurrence; B/C are consumed directly.
        b = step.b_raw[0]
        c = step.c_raw[0]
        alpha = torch.exp(torch.tensor(step.a * step.dt, dtype=DTYPE))
        state = alpha * state + step.dt * step.x[:, None] * b[None, :]
        y = state @ c + step.skip * step.x
        frames.append(torch.cat((state.flatten(), y)))
    return torch.stack(frames)


def _write_tensor(f, tensor):
    tensor.detach().cpu().contiguous().numpy().astype("<f8", copy=False).tofile(f)


def write_case(path: str, case: Case):
    with open(path, "wb") as f:
        f.write(struct.pack("<8sIIIII", INPUT_MAGIC, len(case.steps), STATE_N,
                            HEAD_P, case.rank, ANGLE_N))
        for t in (case.state0, case.b_state0, case.x_state0, case.angle_state0):
            _write_tensor(f, t)
        for s in case.steps:
            f.write(struct.pack("<4d", s.a, s.dt, s.trap, s.skip))
            for t in (s.x, s.b_raw, s.c_raw, s.b_bias, s.c_bias, s.angle_proj,
                      s.x_proj, s.out_proj, s.z, s.z_proj):
                _write_tensor(f, t)


def write_expected(path: str, trace: torch.Tensor, case: Case, mode: int):
    with open(path, "wb") as f:
        f.write(struct.pack("<8sIIIII", OUTPUT_MAGIC, len(case.steps), STATE_N,
                            HEAD_P, case.rank, mode))
        _write_tensor(f, trace)


def read_output(path: str, mode: int):
    with open(path, "rb") as f:
        magic, steps, n, p, rank, file_mode = struct.unpack("<8sIIIII", f.read(28))
        if magic != OUTPUT_MAGIC or file_mode != mode:
            raise ValueError(f"Unexpected output header in {path}")
        values = np.fromfile(f, dtype="<f8")
    per_frame = p * n + p
    if mode == 1:  # Mamba-3 trace includes angle, B cache, and X cache states.
        per_frame += n // 4 + rank * n + p
    if values.size != steps * per_frame:
        raise ValueError(f"Wrong output size in {path}: {values.size}, expected {steps * per_frame}")
    return values.reshape(steps, per_frame)


def flatten_trace(trace: torch.Tensor) -> np.ndarray:
    return trace.detach().cpu().contiguous().numpy().astype("<f8", copy=False)

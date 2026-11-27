#!/usr/bin/env python3
"""Generate bonus comparison plots in the plots/ folder."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(HERE, "results", "mamba3_cpu_results.csv")
PLOTS = os.path.join(HERE, "plots")
os.makedirs(PLOTS, exist_ok=True)

with open(RESULTS, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

names = ["Mamba-2 SISO", "Mamba-3 SISO", "Mamba-3 MIMO-R4"]
lookup = {
    "Mamba-2 SISO": "Mamba-2 SISO",
    "Mamba-3 SISO": "Mamba-3 SISO",
    "Mamba-3 MIMO-R4": "Mamba-3 MIMO rank-4",
}
means, stds, intensities = [], [], []
for name in names:
    row = next(r for r in rows if r["mode"] == lookup[name] and r["backend"] == "avx2")
    means.append(float(row["mean_us_per_step"]))
    stds.append(float(row["std_us_per_step"]))
    intensities.append(float(row["estimated_arithmetic_intensity_flop_per_byte"]))

colors = ["#67768A", "#3478A8", "#D17A32"]

# Fig 1: Latency comparison
fig, ax = plt.subplots(figsize=(6.4, 4.0))
bars = ax.bar(names, means, yerr=stds, capsize=4, color=colors, width=0.6)
ax.set_ylabel("Latency per decode step (us)")
ax.set_title("CPU step latency (AVX2)")
ax.tick_params(axis="x", rotation=15)
ax.grid(True, axis="y", alpha=0.25)
ymax = max(m + s for m, s in zip(means, stds))
ax.set_ylim(0, ymax * 1.18)
for i, (m, s) in enumerate(zip(means, stds)):
    ax.text(i, m + s + ymax * 0.03, f"{m:.2f}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS, "fig1_latency.png"), dpi=180)
plt.close(fig)

# Fig 2: Arithmetic intensity comparison
fig, ax = plt.subplots(figsize=(6.4, 4.0))
bars = ax.bar(names, intensities, color=colors, width=0.6)
ax.set_ylabel("Estimated arithmetic intensity (FLOP/byte)")
ax.set_title("Arithmetic-intensity estimate")
ax.tick_params(axis="x", rotation=15)
ax.grid(True, axis="y", alpha=0.25)
ymax = max(intensities)
ax.set_ylim(0, ymax * 1.18)
for i, value in enumerate(intensities):
    ax.text(i, value + ymax * 0.03, f"{value:.2f}", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS, "fig2_intensity.png"), dpi=180)
plt.close(fig)

# Fig 3: Scalar vs AVX2 speedup
fig, ax = plt.subplots(figsize=(6.4, 4.0))
scalar_means = []
avx2_means = []
for name in names:
    srow = next(r for r in rows if r["mode"] == lookup[name] and r["backend"] == "scalar")
    arow = next(r for r in rows if r["mode"] == lookup[name] and r["backend"] == "avx2")
    scalar_means.append(float(srow["mean_us_per_step"]))
    avx2_means.append(float(arow["mean_us_per_step"]))
x = range(len(names))
w = 0.35
ax.bar([i - w/2 for i in x], scalar_means, w, label="Scalar", color="#999999")
ax.bar([i + w/2 for i in x], avx2_means, w, label="AVX2", color="#3478A8")
ax.set_xticks(list(x), names, rotation=15)
ax.set_ylabel("Latency per decode step (us)")
ax.set_title("Scalar vs AVX2 backend")
ax.grid(True, axis="y", alpha=0.25)
ax.legend()
ymax = max(max(scalar_means), max(avx2_means))
ax.set_ylim(0, ymax * 1.18)
for i in range(len(names)):
    ax.text(i - w/2, scalar_means[i] + ymax * 0.02, f"{scalar_means[i]:.2f}", ha="center", fontsize=7)
    ax.text(i + w/2, avx2_means[i] + ymax * 0.02, f"{avx2_means[i]:.2f}", ha="center", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(PLOTS, "fig3_backend.png"), dpi=180)
plt.close(fig)

print("Generated 3 plots in", PLOTS)
for fn in sorted(os.listdir(PLOTS)):
    print(" ", fn)
